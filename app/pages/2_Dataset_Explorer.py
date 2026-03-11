from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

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

from app.components.ui import dataset_path_widget
from app.components.viz import draw_boxes, to_rgb_uint8
from src.data.rsna_dataset import load_rsna_labels, read_dicom_image
from src.utils.config import get_settings


st.set_page_config(page_title="Dataset Explorer", layout="wide")
st.title("Dataset Explorer")

settings = get_settings()
rsna_data_dir = dataset_path_widget(settings.rsna_data_dir, settings.project_root, key="explorer_rsna_data_dir")
labels_csv = rsna_data_dir / "stage_2_train_labels.csv"
train_dir = rsna_data_dir / "stage_2_train_images"

if not labels_csv.exists() or not train_dir.exists():
    st.error("Could not find RSNA labels/images. Please check RSNA data directory.")
    st.stop()


@st.cache_data(show_spinner=False)
def load_cached(pathsig: str):
    label_map, df = load_rsna_labels(labels_csv)
    return label_map, df


label_map, df = load_cached(str(labels_csv))
num_patients = len(label_map)
pos_patients = sum(int(v.label) for v in label_map.values())
neg_patients = num_patients - pos_patients

col1, col2, col3 = st.columns(3)
col1.metric("Patients", num_patients)
col2.metric("Positive", pos_patients)
col3.metric("Negative", neg_patients)

st.markdown("### Bounding Box Statistics (positives)")
pos_rows = df[df["Target"] == 1].dropna(subset=["width", "height"])
if len(pos_rows) > 0:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(pos_rows["width"], pos_rows["height"], alpha=0.4, s=8)
    ax.set_xlabel("width")
    ax.set_ylabel("height")
    ax.set_title("RSNA GT box width vs height")
    st.pyplot(fig)
else:
    st.write("No positive boxes found in CSV.")

st.markdown("### Sample Viewer")
class_filter = st.selectbox("Class filter", ["all", "positive", "negative"], index=0)
patient_ids = sorted(label_map.keys())
if class_filter == "positive":
    patient_ids = [pid for pid in patient_ids if label_map[pid].label == 1]
elif class_filter == "negative":
    patient_ids = [pid for pid in patient_ids if label_map[pid].label == 0]

patient_id = st.selectbox("Patient ID", patient_ids, index=0 if patient_ids else None)
if patient_id:
    image_path = train_dir / f"{patient_id}.dcm"
    image = read_dicom_image(image_path)
    image_with_boxes = draw_boxes(to_rgb_uint8(image), label_map[patient_id].boxes, color=(0, 255, 0), label="GT")

    c1, c2 = st.columns(2)
    c1.image(to_rgb_uint8(image), caption="Original DICOM", use_container_width=True)
    c2.image(image_with_boxes, caption="Ground truth boxes", use_container_width=True)

    st.write(
        {
            "patient_id": patient_id,
            "label": label_map[patient_id].label,
            "num_gt_boxes": int(label_map[patient_id].boxes.shape[0]),
        }
    )
