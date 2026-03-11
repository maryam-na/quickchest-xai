from __future__ import annotations

from typing import Any, Iterable

import numpy as np


def binary_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """AUC via rank statistic (equivalent to ROC AUC)."""
    y_true = y_true.astype(int)
    y_prob = y_prob.astype(float)

    pos = np.sum(y_true == 1)
    neg = np.sum(y_true == 0)
    if pos == 0 or neg == 0:
        return float("nan")

    order = np.argsort(y_prob)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_prob) + 1)

    pos_ranks = ranks[y_true == 1].sum()
    auc = (pos_ranks - pos * (pos + 1) / 2.0) / (pos * neg)
    return float(auc)


def classification_metrics(y_true: Iterable[int], y_prob: Iterable[float], threshold: float = 0.5) -> dict[str, float]:
    yt = np.array(list(y_true), dtype=np.int32)
    yp = np.array(list(y_prob), dtype=np.float32)
    pred = (yp >= threshold).astype(np.int32)

    tp = int(np.sum((pred == 1) & (yt == 1)))
    tn = int(np.sum((pred == 0) & (yt == 0)))
    fp = int(np.sum((pred == 1) & (yt == 0)))
    fn = int(np.sum((pred == 0) & (yt == 1)))

    sensitivity = tp / (tp + fn + 1e-8)
    specificity = tn / (tn + fp + 1e-8)
    precision = tp / (tp + fp + 1e-8)
    recall = sensitivity
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    accuracy = (tp + tn) / max(len(yt), 1)

    return {
        "auc": binary_auc(yt, yp),
        "accuracy": float(accuracy),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
    }


def roc_curve_points(y_true: Iterable[int], y_prob: Iterable[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute ROC points without external dependencies.

    Returns arrays: fpr, tpr, thresholds sorted from high->low threshold.
    """
    yt = np.array(list(y_true), dtype=np.int32)
    yp = np.array(list(y_prob), dtype=np.float32)

    if yt.size == 0:
        return np.array([0.0, 1.0], dtype=np.float32), np.array([0.0, 1.0], dtype=np.float32), np.array(
            [1.0, 0.0], dtype=np.float32
        )

    thresholds = np.unique(yp)[::-1]
    if thresholds.size == 0:
        thresholds = np.array([0.5], dtype=np.float32)

    # Include hard endpoints for complete ROC path.
    thresholds = np.concatenate(([1.0 + 1e-6], thresholds, [-1e-6])).astype(np.float32)

    pos = max(int(np.sum(yt == 1)), 1)
    neg = max(int(np.sum(yt == 0)), 1)

    tpr: list[float] = []
    fpr: list[float] = []
    for thr in thresholds:
        pred = (yp >= thr).astype(np.int32)
        tp = int(np.sum((pred == 1) & (yt == 1)))
        fp = int(np.sum((pred == 1) & (yt == 0)))
        tpr.append(tp / pos)
        fpr.append(fp / neg)

    return np.array(fpr, dtype=np.float32), np.array(tpr, dtype=np.float32), thresholds


def precision_recall_curve_points(
    y_true: Iterable[int], y_prob: Iterable[float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute precision-recall points without external dependencies.

    Returns arrays: recall, precision, thresholds sorted from high->low threshold.
    """
    yt = np.array(list(y_true), dtype=np.int32)
    yp = np.array(list(y_prob), dtype=np.float32)

    if yt.size == 0:
        return (
            np.array([0.0, 1.0], dtype=np.float32),
            np.array([1.0, 0.0], dtype=np.float32),
            np.array([1.0, 0.0], dtype=np.float32),
        )

    thresholds = np.unique(yp)[::-1]
    if thresholds.size == 0:
        thresholds = np.array([0.5], dtype=np.float32)
    thresholds = np.concatenate(([1.0 + 1e-6], thresholds, [-1e-6])).astype(np.float32)

    pos = max(int(np.sum(yt == 1)), 1)
    precision: list[float] = []
    recall: list[float] = []
    for thr in thresholds:
        pred = (yp >= thr).astype(np.int32)
        tp = int(np.sum((pred == 1) & (yt == 1)))
        fp = int(np.sum((pred == 1) & (yt == 0)))
        fn = int(np.sum((pred == 0) & (yt == 1)))

        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        precision.append(float(p))
        recall.append(float(r))

    return np.array(recall, dtype=np.float32), np.array(precision, dtype=np.float32), thresholds


def auc_from_curve(x: np.ndarray, y: np.ndarray) -> float:
    """Area under a curve using trapezoidal rule after sorting x ascending."""
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    if x.size == 0 or y.size == 0:
        return float("nan")
    order = np.argsort(x)
    x_sorted = x[order]
    y_sorted = y[order]
    trapezoid = getattr(np, "trapezoid", None)
    if trapezoid is not None:
        return float(trapezoid(y_sorted, x_sorted))
    return float(np.trapz(y_sorted, x_sorted))


def optimize_threshold_for_f1(
    y_true: Iterable[int],
    y_prob: Iterable[float],
    threshold_grid: Iterable[float] | None = None,
) -> dict[str, float]:
    """
    Find threshold maximizing F1 score on provided labels/probabilities.
    """
    yt = list(y_true)
    yp = list(y_prob)
    if threshold_grid is None:
        threshold_grid = np.linspace(0.05, 0.95, 181).tolist()

    best_threshold = 0.5
    best_metrics = classification_metrics(yt, yp, threshold=best_threshold)
    best_f1 = float(best_metrics.get("f1", float("-inf")))

    for thr in threshold_grid:
        m = classification_metrics(yt, yp, threshold=float(thr))
        f1 = float(m.get("f1", float("-inf")))
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(thr)
            best_metrics = m

    return {
        "threshold": float(best_threshold),
        "f1": float(best_metrics.get("f1", float("nan"))),
        "accuracy": float(best_metrics.get("accuracy", float("nan"))),
        "auc": float(best_metrics.get("auc", float("nan"))),
        "precision": float(best_metrics.get("precision", float("nan"))),
        "recall": float(best_metrics.get("recall", float("nan"))),
    }


def brier_score(y_true: Iterable[int], y_prob: Iterable[float]) -> float:
    yt = np.array(list(y_true), dtype=np.float32)
    yp = np.array(list(y_prob), dtype=np.float32)
    if yt.size == 0:
        return float("nan")
    return float(np.mean((yp - yt) ** 2))


def calibration_curve_data(
    y_true: Iterable[int],
    y_prob: Iterable[float],
    n_bins: int = 10,
) -> dict[str, Any]:
    yt = np.array(list(y_true), dtype=np.int32)
    yp = np.array(list(y_prob), dtype=np.float32)
    if yt.size == 0:
        return {
            "n_bins": int(n_bins),
            "ece": float("nan"),
            "mce": float("nan"),
            "brier_score": float("nan"),
            "bins": [],
        }

    bins = np.linspace(0.0, 1.0, int(n_bins) + 1, dtype=np.float32)
    bin_ids = np.clip(np.digitize(yp, bins[1:-1], right=True), 0, int(n_bins) - 1)

    rows: list[dict[str, float]] = []
    gaps: list[float] = []
    counts: list[int] = []
    total = max(int(yt.size), 1)

    for bin_idx in range(int(n_bins)):
        mask = bin_ids == bin_idx
        count = int(mask.sum())
        left = float(bins[bin_idx])
        right = float(bins[bin_idx + 1])
        if count == 0:
            rows.append(
                {
                    "bin_index": float(bin_idx),
                    "bin_left": left,
                    "bin_right": right,
                    "count": 0.0,
                    "avg_confidence": float("nan"),
                    "accuracy": float("nan"),
                    "gap": float("nan"),
                }
            )
            continue

        avg_confidence = float(np.mean(yp[mask]))
        accuracy = float(np.mean(yt[mask]))
        gap = abs(avg_confidence - accuracy)
        gaps.append(gap)
        counts.append(count)
        rows.append(
            {
                "bin_index": float(bin_idx),
                "bin_left": left,
                "bin_right": right,
                "count": float(count),
                "avg_confidence": avg_confidence,
                "accuracy": accuracy,
                "gap": float(gap),
            }
        )

    weighted_gap = 0.0
    seen = 0
    for row in rows:
        count = int(row["count"])
        if count <= 0:
            continue
        weighted_gap += (count / total) * float(row["gap"])
        seen += 1

    return {
        "n_bins": int(n_bins),
        "ece": float(weighted_gap),
        "mce": float(max(gaps) if gaps else float("nan")),
        "brier_score": float(brier_score(yt, yp)),
        "n_nonempty_bins": float(seen),
        "bins": rows,
    }


def threshold_tradeoff_table(
    y_true: Iterable[int],
    y_prob: Iterable[float],
    thresholds: Iterable[float] | None = None,
) -> list[dict[str, float]]:
    yt = list(y_true)
    yp = list(y_prob)
    if thresholds is None:
        thresholds = np.arange(0.05, 0.951, 0.05).tolist()

    rows: list[dict[str, float]] = []
    for thr in thresholds:
        metrics = classification_metrics(yt, yp, threshold=float(thr))
        rows.append(
            {
                "threshold": float(thr),
                "accuracy": float(metrics["accuracy"]),
                "precision": float(metrics["precision"]),
                "recall": float(metrics["recall"]),
                "f1": float(metrics["f1"]),
                "specificity": float(metrics["specificity"]),
            }
        )
    return rows


def summarize_threshold_tradeoffs(
    rows: list[dict[str, float]],
    min_precision: float = 0.5,
) -> dict[str, Any]:
    if not rows:
        return {
            "best_f1": None,
            "best_recall_under_precision": None,
            "min_precision_constraint": float(min_precision),
        }

    best_f1 = max(rows, key=lambda row: (row["f1"], row["recall"], row["precision"]))
    eligible = [row for row in rows if row["precision"] >= float(min_precision)]
    recall_priority = None
    if eligible:
        recall_priority = max(eligible, key=lambda row: (row["recall"], row["f1"], row["specificity"]))

    return {
        "best_f1": best_f1,
        "best_recall_under_precision": recall_priority,
        "min_precision_constraint": float(min_precision),
    }


def confusion_matrix_counts(y_true: Iterable[int], y_prob: Iterable[float], threshold: float = 0.5) -> np.ndarray:
    """Return confusion matrix as [[tn, fp], [fn, tp]]."""
    yt = np.array(list(y_true), dtype=np.int32)
    yp = np.array(list(y_prob), dtype=np.float32)
    pred = (yp >= threshold).astype(np.int32)

    tp = int(np.sum((pred == 1) & (yt == 1)))
    tn = int(np.sum((pred == 0) & (yt == 0)))
    fp = int(np.sum((pred == 1) & (yt == 0)))
    fn = int(np.sum((pred == 0) & (yt == 1)))
    return np.array([[tn, fp], [fn, tp]], dtype=np.int64)


def token_f1(pred, gold) -> float:
    """
    Demonstrates readiness for clinical text evaluation.

    Placeholder function for token-level F1 computation.
    Returns 0.0 for now.
    """
    return 0.0


def box_iou(box_a: Iterable[float], box_b: Iterable[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in list(box_a)[:4]]
    bx1, by1, bx2, by2 = [float(v) for v in list(box_b)[:4]]

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def best_iou_between_sets(pred_boxes: list[list[float]], gt_boxes: list[list[float]]) -> float:
    if not pred_boxes or not gt_boxes:
        return 0.0
    best = 0.0
    for pb in pred_boxes:
        for gb in gt_boxes:
            best = max(best, box_iou(pb, gb))
    return best


def localization_metrics(
    predicted_boxes_batch: list[list[list[float]]],
    gt_boxes_batch: list[list[list[float]]],
    thresholds: tuple[float, ...] = (0.1, 0.3, 0.5),
) -> dict[str, float]:
    ious: list[float] = []
    for pred_boxes, gt_boxes in zip(predicted_boxes_batch, gt_boxes_batch):
        if len(gt_boxes) == 0:
            continue
        ious.append(best_iou_between_sets(pred_boxes, gt_boxes))

    if not ious:
        result = {"n_samples": 0.0, "mean_iou": float("nan"), "median_iou": float("nan")}
        for thr in thresholds:
            result[f"hit_rate@{thr}"] = float("nan")
        return result

    arr = np.array(ious, dtype=np.float32)
    result: dict[str, float] = {
        "n_samples": float(len(arr)),
        "mean_iou": float(arr.mean()),
        "median_iou": float(np.median(arr)),
    }
    for thr in thresholds:
        result[f"hit_rate@{thr}"] = float(np.mean(arr >= thr))
    return result
