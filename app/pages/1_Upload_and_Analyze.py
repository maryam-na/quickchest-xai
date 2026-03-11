from __future__ import annotations

import base64
import html
import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pydicom
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[2]
ROOT_STR = str(ROOT)
if ROOT_STR in sys.path:
    sys.path.remove(ROOT_STR)
sys.path.insert(0, ROOT_STR)

existing_src = sys.modules.get("src")
if existing_src is not None:
    src_origins: list[str] = []
    src_file = getattr(existing_src, "__file__", None)
    if src_file:
        src_origins.append(src_file)
    src_path = getattr(existing_src, "__path__", None)
    if src_path is not None:
        src_origins.extend([str(p) for p in src_path])

    in_project = any(str(Path(p).resolve()).startswith(ROOT_STR) for p in src_origins if p)
    if not in_project:
        for mod_name in list(sys.modules.keys()):
            if mod_name == "src" or mod_name.startswith("src."):
                del sys.modules[mod_name]

from app.components.agent import AnalysisAgent
from app.components.ui import (
    checkpoint_widget,
    dataset_path_widget,
    multi_checkpoint_widget,
    render_prediction_header,
    render_trace,
)
from app.components.viz import draw_boxes, overlay_cam, to_rgb_uint8
from src.data.rsna_dataset import load_rsna_labels, read_dicom_image
from src.data.transforms import RSNATransform
from src.models.inference import load_checkpoint_ensemble, predict_proba_ensemble
from src.utils.config import get_device, get_settings


st.set_page_config(page_title="Upload and Analyze", layout="wide")
st.title("Upload and Analyze")

settings = get_settings()
rsna_data_dir = dataset_path_widget(settings.rsna_data_dir, settings.project_root)
checkpoint_path = checkpoint_widget(
    settings.default_checkpoint,
    settings.project_root,
    settings.artifacts_dir,
    key="upload_primary_checkpoint",
)
ensemble_checkpoint_paths = multi_checkpoint_widget(
    "Additional ensemble checkpoints",
    settings.default_ensemble_checkpoints,
    settings.project_root,
    settings.artifacts_dir,
    key="upload_ensemble_checkpoints",
    sidebar=True,
    exclude_paths=[checkpoint_path],
)
use_tta_flip = st.sidebar.checkbox("Use horizontal flip TTA", value=settings.default_tta_flip)

cam_threshold = st.sidebar.slider(
    "CAM threshold",
    min_value=0.05,
    max_value=0.95,
    value=float(settings.default_cam_threshold),
    step=0.05,
)
cam_min_area = st.sidebar.number_input(
    "CAM min area (pixels)",
    min_value=16,
    max_value=5000,
    value=int(settings.default_cam_min_area),
    step=16,
)
image_size = st.sidebar.selectbox("Model input image size", options=[224, 320, 384, 448, 512, 640], index=4)


@st.cache_data(show_spinner=False)
def cached_label_map(labels_csv: str):
    return load_rsna_labels(Path(labels_csv))[0]


@st.cache_resource(show_spinner=False)
def load_model_cached(checkpoint_paths: tuple[str, ...]):
    device = get_device()
    checkpoint_list = [Path(p) for p in checkpoint_paths]
    models, metadata_list, resolved_metadata = load_checkpoint_ensemble(checkpoint_list, device=device)
    return models, metadata_list, resolved_metadata, device


def read_uploaded_dicom(uploaded_file) -> np.ndarray:
    ds = pydicom.dcmread(io.BytesIO(uploaded_file.getvalue()))
    image = ds.pixel_array.astype(np.float32)
    image -= image.min()
    max_val = image.max()
    if max_val > 0:
        image /= max_val
    return image


def render_result_image_grid(images: list[tuple[str, np.ndarray]]) -> None:
    """Render all analysis images in one full-width clickable row."""
    if not images:
        st.warning("No images available.")
        return

    encoded: list[tuple[str, str]] = []
    for caption, image in images:
        rgb = to_rgb_uint8(np.array(image))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".png", bgr)
        if not ok:
            continue
        encoded.append((caption, base64.b64encode(buf.tobytes()).decode("ascii")))

    if not encoded:
        st.warning("Failed to render result images.")
        return

    cards: list[str] = []
    for caption, b64 in encoded:
        safe_caption = html.escape(caption, quote=True)
        src = f"data:image/png;base64,{b64}"
        cards.append(
            (
                f'<a class="qcxai-result-card" href="{src}" target="_blank" rel="noopener noreferrer" title="Open full image: {safe_caption}">'
                f'<img src="{src}" alt="{safe_caption}" />'
                f'<div class="qcxai-result-caption">{safe_caption}</div>'
                "</a>"
            )
        )

    col_count = len(encoded)
    gallery_html = (
        "<style>"
        ".qcxai-result-row{display:grid;grid-template-columns:repeat("
        + str(col_count)
        + ",minmax(0,1fr));gap:10px;align-items:start;width:100%;}"
        ".qcxai-result-card{display:block;text-decoration:none;color:inherit;}"
        ".qcxai-result-card img{display:block;width:100%;height:auto;border-radius:8px;border:1px solid #ddd;}"
        ".qcxai-result-caption{margin-top:4px;font-size:0.9rem;text-align:center;color:#666;line-height:1.2;}"
        "</style>"
        f'<div class="qcxai-result-row">{"".join(cards)}</div>'
    )
    st.markdown(gallery_html, unsafe_allow_html=True)


source = st.radio("Image source", options=["Upload DICOM", "RSNA train sample", "RSNA test sample"], horizontal=True)

selected_patient = "uploaded"
image_np: np.ndarray | None = None
gt_boxes: list[list[float]] = []

if source == "Upload DICOM":
    uploaded = st.file_uploader("Upload a DICOM file", type=["dcm"])
    if uploaded is not None:
        image_np = read_uploaded_dicom(uploaded)
        selected_patient = Path(uploaded.name).stem

if source == "RSNA train sample":
    train_dir = rsna_data_dir / "stage_2_train_images"
    labels_csv = rsna_data_dir / "stage_2_train_labels.csv"

    if not train_dir.exists() or not labels_csv.exists():
        st.error("Train image directory or labels CSV not found. Check RSNA data path.")
    else:
        label_map = cached_label_map(str(labels_csv))
        pids = sorted(label_map.keys())
        class_filter = st.selectbox("Filter", ["all", "positive", "negative"], index=0)

        if class_filter == "positive":
            pids = [p for p in pids if label_map[p].label == 1]
        elif class_filter == "negative":
            pids = [p for p in pids if label_map[p].label == 0]

        if not pids:
            st.warning("No patients match this filter.")
        else:
            selected_patient = st.selectbox("Patient ID", pids, index=0)
            image_path = train_dir / f"{selected_patient}.dcm"
            if image_path.exists():
                image_np = read_dicom_image(image_path)
                gt_boxes = label_map[selected_patient].boxes.tolist()

if source == "RSNA test sample":
    test_dir = rsna_data_dir / "stage_2_test_images"
    if not test_dir.exists():
        st.error("Test image directory not found. Check RSNA data path.")
    else:
        test_files = sorted(test_dir.glob("*.dcm"))
        ids = [p.stem for p in test_files[:2000]]
        if not ids:
            st.warning("No DICOM files found in stage_2_test_images.")
        else:
            selected_patient = st.selectbox("Test patient ID", ids, index=0)
            image_np = read_dicom_image(test_dir / f"{selected_patient}.dcm")

if image_np is not None:
    st.image(to_rgb_uint8(image_np), caption="Input image", use_container_width=True)

run = st.button("Run Agent Analysis", type="primary", disabled=image_np is None)
if run and image_np is not None:
    checkpoint_paths = [str(checkpoint_path)]
    checkpoint_paths.extend(str(p) for p in ensemble_checkpoint_paths)
    models, metadata_list, resolved_metadata, device = load_model_cached(tuple(checkpoint_paths))
    metadata = metadata_list[0] if metadata_list else {}
    resolved_checkpoint_paths = list(resolved_metadata.get("checkpoint_paths", checkpoint_paths))

    effective_image_size = int(resolved_metadata.get("image_size", image_size))
    if len(resolved_checkpoint_paths) > 1 or bool(use_tta_flip):
        threshold = float(settings.threshold)
    else:
        threshold = float(resolved_metadata.get("threshold", settings.threshold))
    if metadata and effective_image_size != image_size:
        st.warning(
            f"Checkpoint was trained with image_size={effective_image_size}. "
            f"Using checkpoint value instead of sidebar value ({image_size})."
        )

    transform = RSNATransform(image_size=effective_image_size, augment=False)
    image_tensor, _ = transform(image_np, None)

    agent = AnalysisAgent(
        model=models[0],
        device=device,
        artifact_root=settings.artifacts_dir,
        threshold=threshold,
        enable_llm=False,
        predict_proba_fn=lambda batch: predict_proba_ensemble(models, batch, tta_flip=bool(use_tta_flip)),
        predictor_label=f"ensemble[{len(models)}]_tta_flip={bool(use_tta_flip)}",
    )
    result = agent.analyze(
        image_original=image_np,
        image_tensor=image_tensor,
        patient_id=selected_patient,
        gt_boxes_original=gt_boxes,
        cam_threshold=cam_threshold,
        cam_min_area=int(cam_min_area),
    )

    st.session_state["analysis_result"] = result
    st.session_state["analysis_image"] = image_np
    st.session_state["analysis_predictor"] = {
        "ensemble_size": int(resolved_metadata.get("ensemble_size", len(models))),
        "tta_flip": bool(use_tta_flip),
        "checkpoint_paths": resolved_checkpoint_paths,
    }

if "analysis_result" in st.session_state:
    result = st.session_state["analysis_result"]
    image_np = st.session_state["analysis_image"]
    predictor_info = st.session_state.get("analysis_predictor", {"ensemble_size": 1, "tta_flip": False})

    render_prediction_header(float(result["probability"]), threshold=float(result.get("threshold", 0.5)))
    st.caption(
        f"Inference used {int(predictor_info.get('ensemble_size', 1))} checkpoint(s); "
        f"flip TTA={'on' if bool(predictor_info.get('tta_flip', False)) else 'off'}."
    )

    img_rgb = to_rgb_uint8(image_np)
    cam_overlay = overlay_cam(img_rgb, np.array(result["cam"]))
    pred_img = draw_boxes(img_rgb, result["cam_boxes"], color=(255, 0, 0), label="CAM")
    gt_img = draw_boxes(pred_img, result["gt_boxes"], color=(0, 255, 0), label="GT")
    gallery_images: list[tuple[str, np.ndarray]] = [
        ("Original", img_rgb),
        ("Grad-CAM overlay", cam_overlay),
        ("CAM boxes (red) + Ground truth (green)", gt_img),
        ("Last-conv feature maps", np.array(result["feature_map_grid"])),
    ]

    st.markdown("### Result Images")
    render_result_image_grid(gallery_images)

    st.markdown("### Verification")
    if result["best_iou"] is None:
        st.write("Ground truth not available for this sample.")
    else:
        st.metric("Best IoU (CAM box vs GT box)", f"{float(result['best_iou']):.3f}")

    st.markdown("### Structured Explanation")
    st.text(result["explanation_text"])

    st.markdown("### Run Artifacts")
    st.code(result["run_dir"])
    render_trace(result["trace"])
