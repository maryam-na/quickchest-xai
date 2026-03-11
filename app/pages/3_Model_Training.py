from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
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

from app.components.ui import (
    dataset_path_widget,
    discover_train_history_paths,
    discover_tuning_run_dirs,
    relative_path_input,
    selectable_path_widget,
)
from src.utils.config import get_settings


st.set_page_config(page_title="Model Training", layout="wide")
st.title("Model Training")

settings = get_settings()
rsna_data_dir = dataset_path_widget(settings.rsna_data_dir, settings.project_root, key="train_rsna_data_dir")


def format_duration(seconds: float) -> str:
    seconds = int(max(seconds, 0))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m}m {s}s"
    if m > 0:
        return f"{m}m {s}s"
    return f"{s}s"


def render_train_history(history_path: Path, title: str = "Training Metrics") -> None:
    if not history_path.exists():
        st.info(f"No train history file at: {history_path}")
        return

    payload = json.loads(history_path.read_text(encoding="utf-8"))
    rows = payload.get("history", [])
    if not rows:
        st.warning("Train history exists but has no rows.")
        return

    df = pd.DataFrame(rows).sort_values("epoch")

    st.markdown(f"### {title}")
    c1, c2, c3, c4 = st.columns(4)
    best_idx = df["val_auc"].idxmax() if "val_auc" in df.columns else df.index[-1]
    best = df.loc[best_idx]
    c1.metric("Best Val AUC", f"{float(best.get('val_auc', float('nan'))):.4f}")
    c2.metric("Best Val F1", f"{float(best.get('val_f1', float('nan'))):.4f}")
    c3.metric("Best Val Accuracy", f"{float(best.get('val_accuracy', float('nan'))):.4f}")
    c4.metric("Best Epoch", f"{int(best.get('epoch', 0))}")

    st.dataframe(df, use_container_width=True)

    loss_cols = [c for c in ["train_loss", "val_loss"] if c in df.columns]
    if loss_cols:
        st.markdown("#### Loss Curves")
        st.line_chart(df.set_index("epoch")[loss_cols], use_container_width=True)

    metric_cols = [
        c
        for c in ["val_auc", "val_accuracy", "val_f1", "val_precision", "val_recall", "val_sensitivity", "val_specificity"]
        if c in df.columns
    ]
    if metric_cols:
        st.markdown("#### Validation Curves")
        st.line_chart(df.set_index("epoch")[metric_cols], use_container_width=True)

    curves_png = history_path.parent / "training_curves.png"
    if curves_png.exists():
        st.image(str(curves_png), caption="Saved training_curves.png", use_container_width=True)


def render_tuning_results(run_dir: Path, title: str = "Tuning Results", key_prefix: str = "tune_results") -> None:
    st.markdown(f"### {title}")
    st.caption(f"Run directory: `{run_dir}`")

    leaderboard_path = run_dir / "leaderboard.csv"
    results_path = run_dir / "tuning_results.json"
    plot_path = run_dir / "leaderboard_auc.png"

    if not leaderboard_path.exists():
        st.warning(f"Leaderboard not found: {leaderboard_path}")
        return

    df = pd.read_csv(leaderboard_path)
    if df.empty:
        st.warning("Leaderboard is empty.")
        return

    for col in ["trial_id", "batch_size", "lr", "weight_decay", "mean_val_auc", "mean_val_f1", "mean_val_accuracy"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    payload: dict[str, Any] | None = None
    if results_path.exists():
        payload = json.loads(results_path.read_text(encoding="utf-8"))
        c1, c2, c3 = st.columns(3)
        c1.metric("Trials", int(payload.get("n_trials", len(df))))
        c2.metric("Model", str(payload.get("model_architecture", "resnet50")))
        best_auc_col = "mean_val_auc" if "mean_val_auc" in df.columns else "best_val_auc"
        c3.metric("Best AUC", f"{float(pd.to_numeric(df.get(best_auc_col), errors='coerce').max()):.4f}")
        if "selected_hyperparameters" in payload:
            st.write({"selected_hyperparameters": payload["selected_hyperparameters"]})

    metric_candidates = [c for c in ["mean_val_auc", "mean_val_f1", "mean_val_accuracy", "std_val_auc", "std_val_f1", "std_val_accuracy"] if c in df.columns]
    if not metric_candidates:
        st.warning("No metric columns found in leaderboard.")
        st.dataframe(df, use_container_width=True)
        return

    with st.expander("Filter and Sort", expanded=True):
        col1, col2, col3, col4 = st.columns(4)

        max_rows = int(max(len(df), 1))
        top_n = col1.number_input(
            "Top N rows",
            min_value=1,
            max_value=max_rows,
            value=min(50, max_rows),
            key=f"{key_prefix}_topn",
        )
        sort_col = col2.selectbox("Sort by", metric_candidates, index=0, key=f"{key_prefix}_sortcol")
        sort_asc = col3.checkbox("Ascending sort", value=False, key=f"{key_prefix}_sortasc")
        lr_max = float(df["lr"].max()) if "lr" in df.columns else 1.0
        lr_min = float(df["lr"].min()) if "lr" in df.columns else 0.0
        lr_range = col4.slider(
            "LR range",
            min_value=float(lr_min),
            max_value=float(lr_max),
            value=(float(lr_min), float(lr_max)),
            key=f"{key_prefix}_lrrange",
        )

    filtered = df.copy()
    if "lr" in filtered.columns:
        filtered = filtered[(filtered["lr"] >= lr_range[0]) & (filtered["lr"] <= lr_range[1])]

    if filtered.empty:
        st.warning("No rows match current filters.")
        return

    filtered = filtered.sort_values(sort_col, ascending=sort_asc, na_position="last").head(int(top_n))

    st.markdown("#### Leaderboard")
    st.dataframe(filtered, use_container_width=True)

    best_row = filtered.iloc[0].to_dict()
    st.markdown("#### Best Row (Current View)")
    st.write(best_row)

    st.markdown("#### Metric Comparison by Hyperparameter")
    group_candidates = [c for c in ["batch_size", "lr", "weight_decay"] if c in filtered.columns]
    if group_candidates:
        col7, col8, col9 = st.columns(3)
        group_col = col7.selectbox("Group by", group_candidates, index=0, key=f"{key_prefix}_groupcol")
        metric_col = col8.selectbox("Metric", metric_candidates, index=0, key=f"{key_prefix}_metriccol")
        agg_name = col9.selectbox("Aggregate", ["mean", "median", "max"], index=0, key=f"{key_prefix}_agg")

        grouped = filtered.groupby(group_col, dropna=False)[metric_col].agg(agg_name).reset_index()
        grouped = grouped.sort_values(metric_col, ascending=False)
        st.dataframe(grouped, use_container_width=True)

        chart_df = grouped.set_index(group_col)[[metric_col]].sort_index()
        st.line_chart(chart_df, use_container_width=True)
    else:
        st.info("No hyperparameter columns available for grouped comparison.")

    if "trial_id" in filtered.columns:
        trial_ids = [int(x) for x in pd.to_numeric(filtered["trial_id"], errors="coerce").dropna().astype(int).tolist()]
        if trial_ids:
            selected_trial = st.selectbox("Inspect trial", trial_ids, index=0, key=f"{key_prefix}_trial")
            trial_dir = run_dir / f"trial_{selected_trial:03d}" / "tuning_cv"
            fold_histories = sorted(trial_dir.glob("fold_*/history.json"))
            if fold_histories:
                selected_fold_hist = st.selectbox(
                    "Inspect trial fold history",
                    [str(p) for p in fold_histories],
                    index=0,
                    key=f"{key_prefix}_trial_fold_history",
                )
                payload_hist = json.loads(Path(selected_fold_hist).read_text(encoding="utf-8"))
                fold_df = pd.DataFrame(payload_hist.get("history", []))
                if not fold_df.empty:
                    st.dataframe(fold_df, use_container_width=True)

    if plot_path.exists():
        st.image(str(plot_path), caption="Top trials by mean validation AUC", use_container_width=True)

    final_summary_path = run_dir / "final_cv_summary.json"
    if final_summary_path.exists():
        final_summary = json.loads(final_summary_path.read_text(encoding="utf-8"))
        st.markdown("### Final 5-Fold CV Summary")
        st.write(
            {
                "model_architecture": final_summary.get("model_architecture"),
                "selected_hyperparameters": final_summary.get("selected_hyperparameters"),
                "optimal_threshold": final_summary.get("optimal_threshold"),
            }
        )

        mean_std = final_summary.get("mean_std_metrics", {})
        if mean_std:
            c1, c2, c3 = st.columns(3)
            c1.metric(
                "Accuracy (mean±std)",
                f"{float(mean_std.get('accuracy_mean', float('nan'))):.4f} +/- {float(mean_std.get('accuracy_std', float('nan'))):.4f}",
            )
            c2.metric(
                "AUC (mean±std)",
                f"{float(mean_std.get('auc_mean', float('nan'))):.4f} +/- {float(mean_std.get('auc_std', float('nan'))):.4f}",
            )
            c3.metric(
                "F1 (mean±std)",
                f"{float(mean_std.get('f1_mean', float('nan'))):.4f} +/- {float(mean_std.get('f1_std', float('nan'))):.4f}",
            )

        fold_metrics = final_summary.get("fold_metrics", [])
        if fold_metrics:
            st.markdown("#### Fold Metrics")
            st.dataframe(pd.DataFrame(fold_metrics), use_container_width=True)

        artifacts = final_summary.get("artifacts", {})
        if artifacts:
            st.markdown("#### Final CV Plots")
            for label, path_str in artifacts.items():
                p = Path(path_str)
                if p.exists() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                    st.image(str(p), caption=label, use_container_width=True)


st.markdown("Train Option A model: binary classification + CAM localization.")

tab_train, tab_tune = st.tabs(["Single Run", "Hyperparameter Search"])

with tab_train:
    col1, col2, col3 = st.columns(3)
    epochs = col1.number_input("Epochs", min_value=1, max_value=200, value=5)
    batch_size = col2.number_input("Batch size", min_value=1, max_value=1024, value=32)
    image_size = col3.selectbox("Image size", [224, 320, 384, 448, 512, 640], index=4, key="single_image_size")

    col4, col5, col6 = st.columns(3)
    lr = col4.number_input("Learning rate", min_value=1e-6, max_value=1e-1, value=1e-4, format="%.6f")
    weight_decay = col5.number_input("Weight decay", min_value=0.0, max_value=1e-1, value=1e-4, format="%.6f")
    val_fraction = col6.slider("Validation fraction", min_value=0.05, max_value=0.4, value=0.2, step=0.05)

    col7, col8, col9 = st.columns(3)
    seed = col7.number_input("Seed", min_value=0, max_value=10000, value=42)
    backbone = col8.selectbox("Backbone", ["resnet50"], index=0)
    optimizer = col9.selectbox("Optimizer", ["adam", "adamw", "sgd"], index=0)

    col10, col11, col12 = st.columns(3)
    use_pretrained = col10.checkbox("Use torchvision pretrained weights", value=False)
    augment_policy = col11.selectbox("Train augment policy", ["off", "basic", "moderate"], index=1)
    device_choice = col12.selectbox("Device", ["auto", "cpu", "mps", "cuda"], index=0)

    if device_choice == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        st.warning("MPS is not available in this environment. Training will fail unless you switch device.")
    if device_choice == "cuda" and not torch.cuda.is_available():
        st.warning("CUDA is not available in this environment. Training will fail unless you switch device.")

    output_dir = relative_path_input(
        "Output directory",
        settings.artifacts_dir / "models",
        settings.project_root,
        key="single_output_dir",
    )

    with st.expander("Performance Options", expanded=True):
        c1, c2, c3 = st.columns(3)
        num_workers = c1.number_input("DataLoader workers", min_value=0, max_value=64, value=16, key="single_num_workers")
        prefetch_factor = c2.number_input("Prefetch factor", min_value=1, max_value=16, value=4, key="single_prefetch")
        persistent_workers = c3.checkbox("Persistent workers", value=True, key="single_persistent")

        c4, c5, c6 = st.columns(3)
        amp_mode = c4.selectbox("AMP mode", ["auto", "bf16", "fp16", "off"], index=0, key="single_amp")
        channels_last = c5.checkbox("Channels last", value=True, key="single_channels")
        use_torch_compile = c6.checkbox("torch.compile", value=True, key="single_compile")

        c7, c8 = st.columns(2)
        tf32_enabled = c7.checkbox("Enable TF32 (CUDA)", value=True, key="single_tf32")
        deterministic = c8.checkbox("Deterministic mode", value=False, key="single_det")
        compile_mode = st.selectbox(
            "Compile mode", ["max-autotune", "reduce-overhead", "default"], index=0, key="single_compile_mode"
        )

    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "train.py"),
        "--data-dir",
        str(rsna_data_dir),
        "--output-dir",
        str(output_dir),
        "--epochs",
        str(int(epochs)),
        "--batch-size",
        str(int(batch_size)),
        "--image-size",
        str(int(image_size)),
        "--lr",
        str(float(lr)),
        "--weight-decay",
        str(float(weight_decay)),
        "--optimizer",
        optimizer,
        "--train-augment-policy",
        augment_policy,
        "--val-fraction",
        str(float(val_fraction)),
        "--seed",
        str(int(seed)),
        "--backbone",
        backbone,
        "--device",
        device_choice,
        "--num-workers",
        str(int(num_workers)),
        "--prefetch-factor",
        str(int(prefetch_factor)),
        "--amp",
        amp_mode,
        "--compile-mode",
        compile_mode,
    ]
    if use_pretrained:
        cmd.append("--pretrained")
    cmd.append("--persistent-workers" if persistent_workers else "--no-persistent-workers")
    cmd.append("--channels-last" if channels_last else "--no-channels-last")
    cmd.append("--torch-compile" if use_torch_compile else "--no-torch-compile")
    cmd.append("--tf32" if tf32_enabled else "--no-tf32")
    cmd.append("--deterministic" if deterministic else "--no-deterministic")

    st.markdown("### Command")
    st.code(" ".join(shlex.quote(c) for c in cmd))

    if st.button("Start Training", type="primary"):
        st.markdown("### Live Progress")
        progress_bar = st.progress(0.0, text=f"Epoch 0/{int(epochs)}")
        status_placeholder = st.empty()
        eta_placeholder = st.empty()
        logs_placeholder = st.empty()

        marker_epoch_start_pattern = re.compile(r"QCXAI_EPOCH_START\s+epoch=(\d+)\s+total=(\d+)")
        marker_epoch_done_pattern = re.compile(r"QCXAI_EPOCH_END\s+epoch=(\d+)\s+total=(\d+)")
        epoch_start_pattern = re.compile(r"Epoch\s+(\d+)\s*/\s*(\d+)", re.IGNORECASE)
        epoch_done_pattern = re.compile(r"epoch=(\d+)\s+train_loss=", re.IGNORECASE)

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"

        total_epochs = int(epochs)
        completed_epochs = 0
        logs: list[str] = []
        start_time = time.time()

        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )

        status_placeholder.info("Training process started. Waiting for first epoch logs...")

        assert proc.stdout is not None
        for raw_line in iter(proc.stdout.readline, ""):
            line = raw_line.rstrip()
            if not line:
                continue

            logs.append(line)
            if len(logs) > 500:
                logs = logs[-500:]

            m_marker_start = marker_epoch_start_pattern.search(line)
            if m_marker_start:
                current_epoch = int(m_marker_start.group(1))
                total_epochs = int(m_marker_start.group(2))
                completed_epochs = max(completed_epochs, current_epoch - 1)
                status_placeholder.info(f"Running epoch {current_epoch}/{total_epochs}")

            m_marker_done = marker_epoch_done_pattern.search(line)
            if m_marker_done:
                completed_epochs = max(completed_epochs, int(m_marker_done.group(1)))

            m_start = epoch_start_pattern.search(line)
            if m_start and not m_marker_start:
                current_epoch = int(m_start.group(1))
                total_epochs = int(m_start.group(2))
                completed_epochs = max(completed_epochs, current_epoch - 1)
                status_placeholder.info(f"Running epoch {current_epoch}/{total_epochs}")

            m_done = epoch_done_pattern.search(line)
            if m_done and not m_marker_done:
                completed_epochs = max(completed_epochs, int(m_done.group(1)))

            progress = completed_epochs / max(total_epochs, 1)
            elapsed = time.time() - start_time

            if completed_epochs > 0:
                avg_epoch_sec = elapsed / completed_epochs
                remaining_epochs = max(total_epochs - completed_epochs, 0)
                eta_sec = remaining_epochs * avg_epoch_sec
                eta_placeholder.caption(
                    f"Elapsed: {format_duration(elapsed)} | Estimated remaining: {format_duration(eta_sec)}"
                )
            else:
                eta_placeholder.caption(f"Elapsed: {format_duration(elapsed)} | Estimated remaining: calculating...")

            progress_bar.progress(min(progress, 1.0), text=f"Epoch {completed_epochs}/{total_epochs}")
            logs_placeholder.code("\n".join(logs[-100:]))

        return_code = proc.wait()
        proc.stdout.close()

        st.markdown("### Exit code")
        st.write(return_code)

        if return_code == 0:
            progress_bar.progress(1.0, text=f"Epoch {total_epochs}/{total_epochs}")
            status_placeholder.success("Training completed.")
        else:
            status_placeholder.error("Training failed.")

        st.markdown("### Final Logs (stdout+stderr)")
        st.code("\n".join(logs[-300:]))

        history_path = Path(output_dir) / "train_history.json"
        if return_code == 0:
            st.success("Training completed.")
            render_train_history(history_path, title="Training Metrics (Current Run)")
        else:
            st.error("Training failed. Review the final combined logs above.")

    with st.expander("Load Existing Train History", expanded=False):
        history_path = selectable_path_widget(
            "Train history path",
            Path(output_dir) / "train_history.json",
            settings.project_root,
            discover_train_history_paths(settings.artifacts_dir),
            key="history_path_existing",
            sidebar=False,
        )
        if st.button("Load History", key="load_history_button"):
            render_train_history(history_path, title="Training Metrics (Loaded)")

with tab_tune:
    st.markdown(
        "Random search with 3-fold stratified CV for tuning, then 5-fold CV for final report. "
        "Defaults are optimized for limited cloud sessions."
    )

    c1, c2, c3 = st.columns(3)
    max_trials = c1.number_input("Max random trials", min_value=1, max_value=64, value=8)
    tune_epochs = c2.number_input("Max epochs per tuning fold (<=12)", min_value=1, max_value=12, value=12)
    final_epochs = c3.number_input("Max epochs per final fold", min_value=1, max_value=20, value=12)

    c4, c5, c6 = st.columns(3)
    tuning_folds = c4.number_input("Tuning folds", min_value=3, max_value=5, value=3)
    final_folds = c5.number_input("Final folds", min_value=3, max_value=10, value=5)
    patience = c6.number_input("Early stopping patience", min_value=1, max_value=10, value=3)

    c7, c8 = st.columns(2)
    tune_image_size = c7.selectbox("Image size", [224, 320, 384, 448, 512, 640], index=4, key="tune_image_size")
    tune_output_root = relative_path_input(
        "Tuning artifacts root",
        settings.artifacts_dir / "tuning",
        settings.project_root,
        key="tune_output_root",
        container=c8,
    )

    st.markdown("#### Fixed Search Space (Requested)")
    c9, c10, c11 = st.columns(3)
    lr_values = c9.text_input("Learning rates", "1e-5,3e-5,1e-4,3e-4")
    batch_sizes = c10.text_input("Batch sizes", "16,32")
    weight_decays = c11.text_input("Weight decays", "0,1e-5,1e-4")

    st.markdown("#### Runtime Options")
    c12, c13, c14 = st.columns(3)
    tune_device = c12.selectbox("Device", ["auto", "cpu", "mps", "cuda"], index=0, key="tune_device")
    tune_seed = c13.number_input("Seed", min_value=0, max_value=10000, value=42, key="tune_seed")
    tune_pretrained = c14.checkbox("Use ImageNet pretrained weights", value=True, key="tune_pretrained")

    c15, c16, c17 = st.columns(3)
    tune_num_workers = c15.number_input("DataLoader workers", min_value=0, max_value=64, value=16, key="tune_workers")
    tune_prefetch_factor = c16.number_input("Prefetch factor", min_value=1, max_value=16, value=2, key="tune_prefetch")
    tune_persistent_workers = c17.checkbox("Persistent workers", value=True, key="tune_persistent")

    c18, c19, c20 = st.columns(3)
    tune_amp_mode = c18.selectbox("AMP mode", ["auto", "bf16", "fp16", "off"], index=0, key="tune_amp")
    tune_channels_last = c19.checkbox("Channels last", value=True, key="tune_channels")
    tune_compile = c20.checkbox("torch.compile", value=False, key="tune_compile")

    c21, c22, c23 = st.columns(3)
    tune_tf32 = c21.checkbox("TF32", value=True, key="tune_tf32")
    tune_deterministic = c22.checkbox("Deterministic", value=True, key="tune_det")
    tune_train_augment = c23.selectbox("Train augment policy", ["off", "basic", "moderate"], index=1, key="tune_aug")

    c24, c25 = st.columns(2)
    tune_head_only = c24.checkbox("Tune head-only (freeze backbone)", value=True, key="tune_head_only")
    final_head_only = c25.checkbox("Final CV head-only (faster)", value=True, key="final_head_only")

    tune_cmd = [
        sys.executable,
        str(ROOT / "scripts" / "tune.py"),
        "--data-dir",
        str(rsna_data_dir),
        "--output-dir",
        str(tune_output_root),
        "--max-trials",
        str(int(max_trials)),
        "--max-epochs",
        str(int(tune_epochs)),
        "--final-epochs",
        str(int(final_epochs)),
        "--tuning-folds",
        str(int(tuning_folds)),
        "--final-folds",
        str(int(final_folds)),
        "--early-stopping-patience",
        str(int(patience)),
        "--image-size",
        str(int(tune_image_size)),
        "--seed",
        str(int(tune_seed)),
        "--lr-values",
        lr_values,
        "--batch-sizes",
        batch_sizes,
        "--weight-decays",
        weight_decays,
        "--train-augment-policy",
        tune_train_augment,
        "--device",
        tune_device,
        "--num-workers",
        str(int(tune_num_workers)),
        "--prefetch-factor",
        str(int(tune_prefetch_factor)),
        "--amp",
        tune_amp_mode,
    ]

    tune_cmd.append("--pretrained" if tune_pretrained else "--no-pretrained")
    tune_cmd.append("--persistent-workers" if tune_persistent_workers else "--no-persistent-workers")
    tune_cmd.append("--channels-last" if tune_channels_last else "--no-channels-last")
    tune_cmd.append("--torch-compile" if tune_compile else "--no-torch-compile")
    tune_cmd.append("--tf32" if tune_tf32 else "--no-tf32")
    tune_cmd.append("--deterministic" if tune_deterministic else "--no-deterministic")
    tune_cmd.append("--tuning-head-only" if tune_head_only else "--no-tuning-head-only")
    tune_cmd.append("--final-head-only" if final_head_only else "--no-final-head-only")

    st.markdown("### Tuning Command")
    st.code(" ".join(shlex.quote(c) for c in tune_cmd))

    if st.button("Start Hyperparameter Search + Final CV", type="primary"):
        st.markdown("### Live Search Progress")
        progress_bar = st.progress(0.0, text="Trial 0/0")
        status_placeholder = st.empty()
        logs_placeholder = st.empty()

        trial_start_pattern = re.compile(r"QCXAI_TRIAL_START\\s+trial=(\\d+)\\s+total=(\\d+)")
        trial_end_pattern = re.compile(r"QCXAI_TRIAL_END\\s+trial=(\\d+)\\s+total=(\\d+)\\s+status=(\\w+)\\s+best_val_auc=([^\\s]+)")
        final_start_pattern = re.compile(r"QCXAI_FINAL_CV_START")
        final_fold_pattern = re.compile(r"QCXAI_FINAL_CV_FOLD_END\\s+fold=(\\d+)\\s+total=(\\d+)\\s+best_val_auc=([^\\s]+)")
        final_end_pattern = re.compile(r"QCXAI_FINAL_CV_END")

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"

        total_trials = 0
        completed_trials = 0
        logs: list[str] = []

        proc = subprocess.Popen(
            tune_cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )

        assert proc.stdout is not None
        for raw_line in iter(proc.stdout.readline, ""):
            line = raw_line.rstrip()
            if not line:
                continue
            logs.append(line)
            if len(logs) > 900:
                logs = logs[-900:]

            m_start = trial_start_pattern.search(line)
            if m_start:
                current_trial = int(m_start.group(1))
                total_trials = int(m_start.group(2))
                completed_trials = max(completed_trials, current_trial - 1)
                status_placeholder.info(f"Running trial {current_trial}/{total_trials}")

            m_end = trial_end_pattern.search(line)
            if m_end:
                completed_trials = max(completed_trials, int(m_end.group(1)))
                status = m_end.group(3)
                best_auc = m_end.group(4)
                status_placeholder.info(
                    f"Completed trial {completed_trials}/{int(m_end.group(2))} | status={status} | best_auc={best_auc}"
                )

            if final_start_pattern.search(line):
                status_placeholder.info("Starting final 5-fold CV with best hyperparameters...")
            m_final_fold = final_fold_pattern.search(line)
            if m_final_fold:
                status_placeholder.info(
                    f"Final CV fold {int(m_final_fold.group(1))}/{int(m_final_fold.group(2))} | best_auc={m_final_fold.group(3)}"
                )
            if final_end_pattern.search(line):
                status_placeholder.success("Final CV completed.")

            progress = completed_trials / max(total_trials, 1)
            progress_bar.progress(min(progress, 1.0), text=f"Trial {completed_trials}/{max(total_trials, 1)}")
            logs_placeholder.code("\\n".join(logs[-140:]))

        return_code = proc.wait()
        proc.stdout.close()

        st.markdown("### Exit code")
        st.write(return_code)
        st.markdown("### Final Logs")
        st.code("\\n".join(logs[-350:]))

        tuning_root = Path(tune_output_root)
        latest_runs = sorted(tuning_root.glob("tune_*"), key=lambda p: p.stat().st_mtime, reverse=True)
        if return_code == 0 and latest_runs:
            progress_bar.progress(1.0, text=f"Trial {max(total_trials, completed_trials)}/{max(total_trials, 1)}")
            latest = latest_runs[0]
            st.success(f"Search and final CV completed: {latest}")
            render_tuning_results(latest, title="Tuning + Final CV Results (Current Run)", key_prefix="tune_current")
        elif return_code != 0:
            st.error("Hyperparameter search failed. Review logs above.")

    with st.expander("Load Existing Tuning Run", expanded=False):
        tuning_root = Path(tune_output_root)
        latest_runs = sorted(tuning_root.glob("tune_*"), key=lambda p: p.stat().st_mtime, reverse=True)
        default_run = str(latest_runs[0]) if latest_runs else str(tuning_root)
        run_dir = selectable_path_widget(
            "Tuning run directory",
            Path(default_run),
            settings.project_root,
            discover_tuning_run_dirs(settings.artifacts_dir),
            key="tune_existing_run_dir",
            sidebar=False,
        )
        if st.button("Load Tuning Results", key="tune_load_existing_button"):
            render_tuning_results(run_dir, title="Tuning + Final CV Results (Loaded)", key_prefix="tune_loaded")
