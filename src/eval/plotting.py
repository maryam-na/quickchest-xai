from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _set_pub_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 180,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )


def plot_training_curves(history_rows: list[dict[str, Any]], path: Path) -> Path:
    """Save training/validation learning curves from train_history rows."""
    _ensure_parent(path)
    if not history_rows:
        raise ValueError("history_rows cannot be empty")
    _set_pub_style()

    df = pd.DataFrame(history_rows).sort_values("epoch")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax = axes[0]
    ax.plot(df["epoch"], df["train_loss"], label="train_loss", marker="o", linewidth=1.5)
    ax.plot(df["epoch"], df["val_loss"], label="val_loss", marker="o", linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Loss Curves")
    ax.grid(alpha=0.2)
    ax.legend()

    ax = axes[1]
    for col in ("val_auc", "val_accuracy", "val_f1", "val_precision", "val_recall"):
        if col in df.columns:
            ax.plot(df["epoch"], df[col], label=col, marker="o", linewidth=1.2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Metric")
    ax.set_ylim(0.0, 1.02)
    ax.set_title("Validation Metrics")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_confusion_matrix(cm: np.ndarray, path: Path) -> Path:
    """Save confusion matrix heatmap from [[tn, fp], [fn, tp]]."""
    _ensure_parent(path)
    _set_pub_style()
    cm = np.array(cm, dtype=np.int64).reshape(2, 2)

    fig, ax = plt.subplots(figsize=(4.5, 4.2))
    im = ax.imshow(cm, cmap="Blues")

    labels = np.array([["TN", "FP"], ["FN", "TP"]])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{labels[i, j]}\n{cm[i, j]}", ha="center", va="center", fontsize=11)

    ax.set_xticks([0, 1], labels=["Pred 0", "Pred 1"])
    ax.set_yticks([0, 1], labels=["True 0", "True 1"])
    ax.set_title("Confusion Matrix")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_roc_curve(fpr: np.ndarray, tpr: np.ndarray, auc: float, path: Path) -> Path:
    """Save ROC curve image."""
    _ensure_parent(path)
    _set_pub_style()

    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.plot(fpr, tpr, color="#1f77b4", linewidth=2, label=f"ROC (AUC={auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_hparam_leaderboard(trials_df: pd.DataFrame, metric_col: str, path: Path, top_k: int = 20) -> Path:
    """Save bar chart of top hyperparameter trials."""
    _ensure_parent(path)
    _set_pub_style()
    if metric_col not in trials_df.columns:
        raise ValueError(f"Missing metric column: {metric_col}")

    df = trials_df.copy().sort_values(metric_col, ascending=False).head(top_k)
    if df.empty:
        raise ValueError("No rows to plot in hyperparameter leaderboard")
    labels = [f"T{int(t)}" for t in df["trial_id"].tolist()] if "trial_id" in df.columns else df.index.astype(str)
    values = df[metric_col].astype(float).tolist()

    fig, ax = plt.subplots(figsize=(max(6.0, len(values) * 0.5), 4.2))
    bars = ax.bar(labels, values, color="#2ca02c")
    ax.set_ylim(max(0.0, min(values) - 0.05), 1.02)
    ax.set_ylabel(metric_col)
    ax.set_xlabel("Trial")
    ax.set_title(f"Top Hyperparameter Trials by {metric_col}")
    ax.grid(axis="y", alpha=0.2)

    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_mean_loss_auc_curves(
    histories_by_fold: list[list[dict[str, Any]]],
    path: Path,
) -> Path:
    """
    Plot mean +/- std training/validation loss and AUC across folds.
    """
    _ensure_parent(path)
    _set_pub_style()
    if not histories_by_fold:
        raise ValueError("histories_by_fold cannot be empty")

    max_epochs = max(len(h) for h in histories_by_fold)
    if max_epochs == 0:
        raise ValueError("Each fold history must contain at least one epoch")

    def collect(metric: str) -> np.ndarray:
        mat = np.full((len(histories_by_fold), max_epochs), np.nan, dtype=np.float32)
        for i, fold_hist in enumerate(histories_by_fold):
            for j, row in enumerate(fold_hist):
                mat[i, j] = float(row.get(metric, np.nan))
        return mat

    train_loss = collect("train_loss")
    val_loss = collect("val_loss")
    train_auc = collect("train_auc")
    val_auc = collect("val_auc")

    epochs = np.arange(1, max_epochs + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for mat, label, color in [
        (train_loss, "Train Loss", "#1f77b4"),
        (val_loss, "Val Loss", "#d62728"),
    ]:
        mean = np.nanmean(mat, axis=0)
        std = np.nanstd(mat, axis=0)
        axes[0].plot(epochs, mean, label=label, color=color, linewidth=2)
        axes[0].fill_between(epochs, mean - std, mean + std, color=color, alpha=0.18)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training vs Validation Loss (mean +/- std)")
    axes[0].legend()

    for mat, label, color in [
        (train_auc, "Train AUC", "#2ca02c"),
        (val_auc, "Val AUC", "#9467bd"),
    ]:
        mean = np.nanmean(mat, axis=0)
        std = np.nanstd(mat, axis=0)
        axes[1].plot(epochs, mean, label=label, color=color, linewidth=2)
        axes[1].fill_between(epochs, mean - std, mean + std, color=color, alpha=0.18)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("AUC")
    axes[1].set_ylim(0.0, 1.01)
    axes[1].set_title("Training vs Validation AUC (mean +/- std)")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_mean_roc_curve(
    fpr_grid: np.ndarray,
    tpr_mean: np.ndarray,
    tpr_std: np.ndarray,
    auc_mean: float,
    auc_std: float,
    path: Path,
) -> Path:
    _ensure_parent(path)
    _set_pub_style()

    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    ax.plot(
        fpr_grid,
        tpr_mean,
        color="#1f77b4",
        linewidth=2.2,
        label=f"Mean ROC (AUC={auc_mean:.4f} +/- {auc_std:.4f})",
    )
    ax.fill_between(
        fpr_grid,
        np.clip(tpr_mean - tpr_std, 0.0, 1.0),
        np.clip(tpr_mean + tpr_std, 0.0, 1.0),
        color="#1f77b4",
        alpha=0.2,
        label="Std envelope",
    )
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Mean ROC Curve Across Folds")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_mean_pr_curve(
    recall_grid: np.ndarray,
    precision_mean: np.ndarray,
    precision_std: np.ndarray,
    ap_mean: float,
    ap_std: float,
    path: Path,
) -> Path:
    _ensure_parent(path)
    _set_pub_style()

    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    ax.plot(
        recall_grid,
        precision_mean,
        color="#d62728",
        linewidth=2.2,
        label=f"Mean PR (AP={ap_mean:.4f} +/- {ap_std:.4f})",
    )
    ax.fill_between(
        recall_grid,
        np.clip(precision_mean - precision_std, 0.0, 1.0),
        np.clip(precision_mean + precision_std, 0.0, 1.0),
        color="#d62728",
        alpha=0.2,
        label="Std envelope",
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Mean Precision-Recall Curve Across Folds")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_precision_recall_curve(recall: np.ndarray, precision: np.ndarray, ap: float, path: Path) -> Path:
    """Save a single-run precision-recall curve."""
    _ensure_parent(path)
    _set_pub_style()

    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.plot(recall, precision, color="#d62728", linewidth=2, label=f"PR (AUC={ap:.4f})")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_threshold_tradeoffs(tradeoff_df: pd.DataFrame, path: Path) -> Path:
    """Save threshold-vs-metric tradeoff curves."""
    _ensure_parent(path)
    _set_pub_style()
    if tradeoff_df.empty:
        raise ValueError("tradeoff_df cannot be empty")

    df = tradeoff_df.sort_values("threshold")
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for col, color in [
        ("precision", "#1f77b4"),
        ("recall", "#d62728"),
        ("f1", "#2ca02c"),
        ("specificity", "#9467bd"),
        ("accuracy", "#ff7f0e"),
    ]:
        if col in df.columns:
            ax.plot(df["threshold"], df[col], label=col, linewidth=2, marker="o", markersize=3)
    ax.set_xlim(float(df["threshold"].min()), float(df["threshold"].max()))
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Metric Value")
    ax.set_title("Threshold Tradeoffs")
    ax.legend(loc="best", ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_calibration_curve(calibration: dict[str, Any], path: Path) -> Path:
    """Save a reliability diagram from calibration data."""
    _ensure_parent(path)
    _set_pub_style()

    bins = calibration.get("bins", [])
    if not bins:
        raise ValueError("Calibration bins are required to plot calibration curve")

    xs: list[float] = []
    ys: list[float] = []
    widths: list[float] = []
    counts: list[float] = []
    for row in bins:
        if pd.isna(row.get("avg_confidence")) or pd.isna(row.get("accuracy")):
            continue
        left = float(row["bin_left"])
        right = float(row["bin_right"])
        xs.append(float(row["avg_confidence"]))
        ys.append(float(row["accuracy"]))
        widths.append(max(right - left, 0.02))
        counts.append(float(row["count"]))

    if not xs:
        raise ValueError("Calibration bins are empty after filtering")

    fig, ax1 = plt.subplots(figsize=(5.6, 4.6))
    ax1.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="Perfect calibration")
    ax1.plot(xs, ys, color="#1f77b4", marker="o", linewidth=2, label="Model")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xlabel("Mean predicted confidence")
    ax1.set_ylabel("Observed accuracy")
    ax1.set_title(
        f"Calibration Curve\nECE={calibration.get('ece', float('nan')):.4f} | "
        f"Brier={calibration.get('brier_score', float('nan')):.4f}"
    )

    ax2 = ax1.twinx()
    ax2.bar(xs, counts, width=widths, alpha=0.16, color="#ff7f0e", label="Bin count")
    ax2.set_ylabel("Bin count")

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper left")

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
