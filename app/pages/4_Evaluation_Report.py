from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path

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

from app.components.ui import checkpoint_widget, dataset_path_widget, multi_checkpoint_widget, relative_path_input
from src.utils.config import get_settings


st.set_page_config(page_title="Evaluation Report", layout="wide")
st.title("Evaluation Report")

settings = get_settings()
rsna_data_dir = dataset_path_widget(settings.rsna_data_dir, settings.project_root, key="eval_rsna_data_dir")
checkpoint = checkpoint_widget(
    settings.default_checkpoint,
    settings.project_root,
    settings.artifacts_dir,
    key="eval_primary_checkpoint",
    sidebar=False,
)
ensemble_checkpoints = multi_checkpoint_widget(
    "Additional ensemble checkpoints",
    settings.default_ensemble_checkpoints,
    settings.project_root,
    settings.artifacts_dir,
    key="eval_ensemble_checkpoints",
    sidebar=False,
    exclude_paths=[checkpoint],
)
tta_flip = st.checkbox("Use horizontal flip TTA", value=settings.default_tta_flip)

batch_size = st.number_input("Batch size", min_value=1, max_value=64, value=8)
cam_threshold = st.slider(
    "CAM threshold",
    min_value=0.05,
    max_value=0.95,
    value=float(settings.default_cam_threshold),
    step=0.05,
)
cam_min_area = st.number_input(
    "CAM min area",
    min_value=16,
    max_value=5000,
    value=int(settings.default_cam_min_area),
    step=16,
)
val_fraction = st.slider("Validation fraction", min_value=0.05, max_value=0.4, value=0.2, step=0.05)
seed = st.number_input("Seed", min_value=0, max_value=10000, value=42)

output_root = relative_path_input(
    "Evaluation artifacts root",
    settings.artifacts_dir / "reports",
    settings.project_root,
    key="eval_output_root",
)

cmd = [
    sys.executable,
    str(ROOT / "scripts" / "evaluate.py"),
    "--data-dir",
    str(rsna_data_dir),
    "--checkpoint",
    str(checkpoint),
    "--output-dir",
    str(output_root),
    "--batch-size",
    str(int(batch_size)),
    "--cam-threshold",
    str(float(cam_threshold)),
    "--cam-min-area",
    str(int(cam_min_area)),
    "--val-fraction",
    str(float(val_fraction)),
    "--seed",
    str(int(seed)),
]

if ensemble_checkpoints:
    cmd.extend(["--ensemble-checkpoints", ",".join(str(path) for path in ensemble_checkpoints)])
if tta_flip:
    cmd.append("--tta-flip")

st.markdown("### Command")
st.code(" ".join(shlex.quote(c) for c in cmd))

if st.button("Run Evaluation", type="primary"):
    with st.spinner("Evaluating model..."):
        proc = subprocess.run(cmd, capture_output=True, text=True)

    st.markdown("### Exit code")
    st.write(proc.returncode)

    st.markdown("### Stdout")
    st.code(proc.stdout[-12000:] if proc.stdout else "")

    st.markdown("### Stderr")
    st.code(proc.stderr[-12000:] if proc.stderr else "")

    if proc.returncode != 0:
        st.error("Evaluation failed. Review stderr above.")
    else:
        st.success("Evaluation completed.")

latest_runs = sorted(output_root.glob("eval_*"), key=lambda p: p.stat().st_mtime, reverse=True)
if latest_runs:
    latest = latest_runs[0]
    metrics_path = latest / "metrics.json"
    report_path = latest / "report.md"

    st.markdown(f"### Latest Report: `{latest}`")

    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        cls = metrics.get("classification", {})
        loc = metrics.get("localization", {})
        cm = metrics.get("confusion_matrix", {})
        roc = metrics.get("roc", {})
        artifacts = metrics.get("artifacts", {})

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("ROC-AUC", f"{float(cls.get('auc', float('nan'))):.4f}")
        c2.metric("Accuracy", f"{float(cls.get('accuracy', float('nan'))):.4f}")
        c3.metric("F1", f"{float(cls.get('f1', float('nan'))):.4f}")
        c4.metric("Mean IoU", f"{float(loc.get('mean_iou', float('nan'))):.4f}")

        st.markdown("#### Classification Metrics")
        cls_df = pd.DataFrame({"metric": list(cls.keys()), "value": list(cls.values())})
        st.dataframe(cls_df, use_container_width=True)

        st.markdown("#### Localization Metrics")
        loc_df = pd.DataFrame({"metric": list(loc.keys()), "value": list(loc.values())})
        st.dataframe(loc_df, use_container_width=True)

        if cm and "matrix" in cm:
            st.markdown("#### Confusion Matrix")
            cm_df = pd.DataFrame(cm["matrix"], index=["True 0", "True 1"], columns=["Pred 0", "Pred 1"])
            st.dataframe(cm_df, use_container_width=True)

        if roc and "fpr" in roc and "tpr" in roc:
            st.markdown("#### ROC Curve")
            roc_df = pd.DataFrame({"fpr": roc["fpr"], "tpr": roc["tpr"]}).sort_values("fpr")
            st.line_chart(roc_df.set_index("fpr"), use_container_width=True)

        if artifacts:
            st.markdown("#### Saved Plot Artifacts")
            for label, path_str in artifacts.items():
                path = Path(path_str)
                if not path.is_absolute():
                    path = (ROOT / path).resolve()
                if path.exists():
                    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                        st.image(str(path), caption=label, use_container_width=True)
                    else:
                        st.markdown(f"- **{label}**: `{path}`")

        if metrics.get("samples"):
            st.markdown("#### Sample-Level Localization (subset)")
            sample_df = pd.DataFrame(metrics["samples"])
            st.dataframe(sample_df.head(200), use_container_width=True)

    if report_path.exists():
        st.markdown("#### Markdown report")
        st.markdown(report_path.read_text(encoding="utf-8"))
