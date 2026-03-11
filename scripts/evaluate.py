from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT_STR = str(PROJECT_ROOT)
if PROJECT_ROOT_STR in sys.path:
    sys.path.remove(PROJECT_ROOT_STR)
sys.path.insert(0, PROJECT_ROOT_STR)

from src.data.rsna_dataset import build_train_val_datasets, rsna_collate_fn
from src.eval.metrics import (
    auc_from_curve,
    best_iou_between_sets,
    calibration_curve_data,
    classification_metrics,
    confusion_matrix_counts,
    localization_metrics,
    precision_recall_curve_points,
    roc_curve_points,
    summarize_threshold_tradeoffs,
    threshold_tradeoff_table,
)
from src.eval.plotting import (
    plot_calibration_curve,
    plot_confusion_matrix,
    plot_precision_recall_curve,
    plot_roc_curve,
    plot_threshold_tradeoffs,
)
from src.eval.report import generate_markdown_report, save_markdown_report
from src.explain.cam_bbox import cam_to_bboxes
from src.explain.gradcam import create_cam_extractor
from src.models.inference import load_checkpoint_ensemble, parse_checkpoint_list, predict_proba_ensemble
from src.utils.config import get_device, seed_everything
from src.utils.io import save_json, timestamp_id
from src.utils.logging import get_logger


logger = get_logger("evaluate")


def parse_float_list(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def parse_int_list(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def summarize_iou_values(ious: list[float], thresholds: tuple[float, ...] = (0.1, 0.3, 0.5)) -> dict[str, float]:
    if not ious:
        result = {"n_samples": 0.0, "mean_iou": float("nan"), "median_iou": float("nan")}
        for thr in thresholds:
            result[f"hit_rate@{thr}"] = float("nan")
        return result

    arr = np.array(ious, dtype=np.float32)
    result: dict[str, float] = {
        "n_samples": float(arr.size),
        "mean_iou": float(arr.mean()),
        "median_iou": float(np.median(arr)),
    }
    for thr in thresholds:
        result[f"hit_rate@{thr}"] = float(np.mean(arr >= thr))
    return result


def config_key(method: str, threshold: float, min_area: int) -> tuple[str, float, int]:
    return (str(method).lower(), float(threshold), int(min_area))


def evaluate_localization_grid(
    loader: DataLoader,
    model: torch.nn.Module,
    device: torch.device,
    cam_methods: list[str],
    cam_thresholds: list[float],
    cam_min_areas: list[int],
    max_samples: int,
) -> list[dict[str, Any]]:
    configs = [
        {"cam_method": method, "cam_threshold": float(cam_threshold), "cam_min_area": int(cam_min_area)}
        for method in cam_methods
        for cam_threshold in cam_thresholds
        for cam_min_area in cam_min_areas
    ]
    iou_map: dict[tuple[str, float, int], list[float]] = {
        config_key(cfg["cam_method"], cfg["cam_threshold"], cfg["cam_min_area"]): [] for cfg in configs
    }

    extractors = {
        method: create_cam_extractor(method, model=model, target_layer=model.get_target_layer()) for method in cam_methods
    }

    processed = 0
    try:
        for batch in tqdm(loader, desc="localization_grid"):
            if processed >= max_samples:
                break

            images = batch["image"].to(device)
            for i in range(images.shape[0]):
                gt = batch["boxes"][i].cpu().numpy().tolist()
                if len(gt) == 0:
                    continue
                if processed >= max_samples:
                    break

                one_image = images[i : i + 1]
                gt_list = [list(map(float, b[:4])) for b in gt]
                processed += 1

                cams_by_method: dict[str, np.ndarray] = {}
                for method, extractor in extractors.items():
                    cam_t, _, _ = extractor.generate(one_image)
                    cams_by_method[method] = cam_t[0].detach().cpu().numpy()

                for cfg in configs:
                    boxes = cam_to_bboxes(
                        cams_by_method[cfg["cam_method"]],
                        threshold=cfg["cam_threshold"],
                        min_area=cfg["cam_min_area"],
                    )
                    iou = best_iou_between_sets(boxes, gt_list)
                    iou_map[config_key(cfg["cam_method"], cfg["cam_threshold"], cfg["cam_min_area"])].append(float(iou))
    finally:
        for extractor in extractors.values():
            extractor.remove_hooks()

    rows: list[dict[str, Any]] = []
    for cfg in configs:
        metrics = summarize_iou_values(iou_map[config_key(cfg["cam_method"], cfg["cam_threshold"], cfg["cam_min_area"])])
        rows.append({**cfg, **metrics})

    rows.sort(
        key=lambda row: (
            float(row.get("mean_iou", float("-inf"))),
            float(row.get("hit_rate@0.3", float("-inf"))),
            float(row.get("median_iou", float("-inf"))),
        ),
        reverse=True,
    )
    return rows


def collect_localization_samples(
    loader: DataLoader,
    model: torch.nn.Module,
    models: list[torch.nn.Module],
    device: torch.device,
    cam_method: str,
    cam_threshold: float,
    cam_min_area: int,
    max_samples: int,
    tta_flip: bool,
) -> tuple[list[list[list[float]]], list[list[list[float]]], list[dict[str, float]]]:
    extractor = create_cam_extractor(cam_method, model=model, target_layer=model.get_target_layer())
    pred_boxes_batch: list[list[list[float]]] = []
    gt_boxes_batch: list[list[list[float]]] = []
    sample_rows: list[dict[str, float]] = []
    processed = 0

    try:
        for batch in tqdm(loader, desc="localization_best"):
            if processed >= max_samples:
                break

            images = batch["image"].to(device)
            probs = predict_proba_ensemble(models, images, tta_flip=tta_flip).cpu().numpy()

            for i in range(images.shape[0]):
                gt = batch["boxes"][i].cpu().numpy().tolist()
                if len(gt) == 0:
                    continue
                if processed >= max_samples:
                    break

                one_image = images[i : i + 1]
                cam_t, _, _ = extractor.generate(one_image)
                cam = cam_t[0].detach().cpu().numpy()
                pred_boxes = cam_to_bboxes(cam, threshold=cam_threshold, min_area=cam_min_area)

                gt_list = [list(map(float, b[:4])) for b in gt]
                pred_list = [list(map(float, b[:4])) + [float(b[4])] for b in pred_boxes]
                best_iou = best_iou_between_sets(pred_list, gt_list)

                pred_boxes_batch.append(pred_list)
                gt_boxes_batch.append(gt_list)
                sample_rows.append(
                    {
                        "patient_id": batch["patient_id"][i],
                        "probability": float(probs[i]),
                        "best_iou": float(best_iou),
                    }
                )
                processed += 1
    finally:
        extractor.remove_hooks()

    return pred_boxes_batch, gt_boxes_batch, sample_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate classifier + CAM localization")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--ensemble-checkpoints",
        type=str,
        default="",
        help="Optional extra checkpoint paths, comma or newline separated.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/reports"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--cam-method", type=str, default="gradcam", choices=["gradcam", "gradcamplusplus", "hirescam"])
    parser.add_argument("--cam-threshold", type=float, default=0.5)
    parser.add_argument("--cam-min-area", type=int, default=128)
    parser.add_argument(
        "--cam-methods",
        type=str,
        default="gradcam,gradcamplusplus,hirescam",
        help="Comma-separated CAM methods for localization grid search.",
    )
    parser.add_argument(
        "--cam-threshold-grid",
        type=str,
        default="0.35,0.4,0.45,0.5,0.55,0.6",
        help="Comma-separated CAM thresholds for localization grid search.",
    )
    parser.add_argument(
        "--cam-min-area-grid",
        type=str,
        default="64,96,128,160,192",
        help="Comma-separated min-area values for localization grid search.",
    )
    parser.add_argument("--max-localization-samples", type=int, default=400)
    parser.add_argument("--tta-flip", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--calibration-bins", type=int, default=10)
    parser.add_argument("--threshold-grid-step", type=float, default=0.05)
    parser.add_argument("--recall-priority-min-precision", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    device = get_device()
    logger.info("Using device: %s", device)

    checkpoint_paths = [args.checkpoint.expanduser().resolve()]
    checkpoint_paths.extend(parse_checkpoint_list(args.ensemble_checkpoints))
    models, _metadata_list, resolved_metadata = load_checkpoint_ensemble(checkpoint_paths, device=device)
    resolved_checkpoint_paths = [Path(p) for p in resolved_metadata.get("checkpoint_paths", [])]
    threshold = float(args.threshold) if args.threshold is not None else float(resolved_metadata.get("threshold", 0.5))
    image_size = int(resolved_metadata.get("image_size", 512))
    primary_model = models[0]

    _, val_ds = build_train_val_datasets(
        data_dir=args.data_dir,
        image_size=image_size,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=rsna_collate_fn,
    )

    y_true: list[int] = []
    y_prob: list[float] = []
    for batch in tqdm(val_loader, desc="eval_cls"):
        images = batch["image"].to(device)
        labels = batch["label"].cpu().numpy().astype(int)
        probs = predict_proba_ensemble(models, images, tta_flip=bool(args.tta_flip)).cpu().numpy()
        y_true.extend(labels.tolist())
        y_prob.extend(probs.tolist())

    cls = classification_metrics(y_true, y_prob, threshold=threshold)
    cm = confusion_matrix_counts(y_true, y_prob, threshold=threshold)
    fpr, tpr, roc_thresholds = roc_curve_points(y_true, y_prob)
    recall, precision, pr_thresholds = precision_recall_curve_points(y_true, y_prob)
    pr_auc = auc_from_curve(recall, precision)

    calibration = calibration_curve_data(y_true, y_prob, n_bins=int(args.calibration_bins))
    calibration_summary = {
        "n_bins": int(calibration["n_bins"]),
        "n_nonempty_bins": float(calibration.get("n_nonempty_bins", float("nan"))),
        "ece": float(calibration["ece"]),
        "mce": float(calibration["mce"]),
        "brier_score": float(calibration["brier_score"]),
    }

    threshold_grid = np.arange(0.05, 0.950001, max(float(args.threshold_grid_step), 1e-3))
    threshold_rows = threshold_tradeoff_table(y_true, y_prob, thresholds=threshold_grid.tolist())
    threshold_summary = summarize_threshold_tradeoffs(
        threshold_rows,
        min_precision=float(args.recall_priority_min_precision),
    )

    cam_methods = [m.strip().lower() for m in args.cam_methods.split(",") if m.strip()]
    if args.cam_method not in cam_methods:
        cam_methods.append(args.cam_method)

    cam_thresholds = parse_float_list(args.cam_threshold_grid)
    cam_min_areas = parse_int_list(args.cam_min_area_grid)
    if float(args.cam_threshold) not in cam_thresholds:
        cam_thresholds.append(float(args.cam_threshold))
        cam_thresholds = sorted(set(cam_thresholds))
    if int(args.cam_min_area) not in cam_min_areas:
        cam_min_areas.append(int(args.cam_min_area))
        cam_min_areas = sorted(set(cam_min_areas))

    localization_ranking = evaluate_localization_grid(
        loader=val_loader,
        model=primary_model,
        device=device,
        cam_methods=cam_methods,
        cam_thresholds=cam_thresholds,
        cam_min_areas=cam_min_areas,
        max_samples=int(args.max_localization_samples),
    )

    if localization_ranking:
        best_localization = localization_ranking[0]
    else:
        best_localization = {
            "cam_method": args.cam_method,
            "cam_threshold": float(args.cam_threshold),
            "cam_min_area": int(args.cam_min_area),
            "n_samples": 0.0,
            "mean_iou": float("nan"),
            "median_iou": float("nan"),
            "hit_rate@0.1": float("nan"),
            "hit_rate@0.3": float("nan"),
            "hit_rate@0.5": float("nan"),
        }

    selected_localization = next(
        (
            row for row in localization_ranking
            if row["cam_method"] == args.cam_method
            and abs(float(row["cam_threshold"]) - float(args.cam_threshold)) < 1e-8
            and int(row["cam_min_area"]) == int(args.cam_min_area)
        ),
        None,
    )
    if selected_localization is None:
        selected_localization = dict(best_localization)

    pred_boxes_batch, gt_boxes_batch, sample_rows = collect_localization_samples(
        loader=val_loader,
        model=primary_model,
        models=models,
        device=device,
        cam_method=str(best_localization["cam_method"]),
        cam_threshold=float(best_localization["cam_threshold"]),
        cam_min_area=int(best_localization["cam_min_area"]),
        max_samples=int(args.max_localization_samples),
        tta_flip=bool(args.tta_flip),
    )
    loc = localization_metrics(pred_boxes_batch, gt_boxes_batch, thresholds=(0.1, 0.3, 0.5))
    loc.update(
        {
            "cam_method": str(best_localization["cam_method"]),
            "cam_threshold": float(best_localization["cam_threshold"]),
            "cam_min_area": float(best_localization["cam_min_area"]),
        }
    )

    run_id = timestamp_id("eval")
    out_dir = args.output_dir / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    roc_img_path = plot_roc_curve(fpr, tpr, float(cls.get("auc", float("nan"))), out_dir / "roc_curve.png")
    cm_img_path = plot_confusion_matrix(cm, out_dir / "confusion_matrix.png")
    pr_img_path = plot_precision_recall_curve(recall, precision, pr_auc, out_dir / "precision_recall_curve.png")
    calibration_plot_path = plot_calibration_curve(calibration, out_dir / "calibration_curve.png")

    threshold_df = pd.DataFrame(threshold_rows)
    threshold_csv_path = out_dir / "threshold_tradeoffs.csv"
    threshold_df.to_csv(threshold_csv_path, index=False)
    threshold_json_path = save_json(out_dir / "threshold_tradeoffs.json", threshold_rows)
    threshold_plot_path = plot_threshold_tradeoffs(threshold_df, out_dir / "threshold_tradeoffs.png")

    calibration_json_path = save_json(out_dir / "calibration_metrics.json", calibration)
    cam_ranking_path = save_json(out_dir / "cam_config_ranking.json", localization_ranking)
    best_cam_path = save_json(out_dir / "best_localization_config.json", best_localization)

    metrics_payload = {
        "classification": cls,
        "localization": loc,
        "localization_selected": selected_localization,
        "localization_grid_top": localization_ranking[:10],
        "best_localization_config": best_localization,
        "calibration": calibration_summary,
        "threshold_tradeoffs": threshold_summary,
        "precision_recall": {
            "recall": [float(x) for x in recall.tolist()],
            "precision": [float(x) for x in precision.tolist()],
            "thresholds": [float(x) for x in pr_thresholds.tolist()],
            "auc": float(pr_auc),
        },
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
            "matrix": cm.tolist(),
        },
        "roc": {
            "fpr": [float(x) for x in fpr.tolist()],
            "tpr": [float(x) for x in tpr.tolist()],
            "thresholds": [float(x) for x in roc_thresholds.tolist()],
            "auc": float(cls.get("auc", float("nan"))),
        },
        "n_eval": len(y_true),
        "n_localization": len(pred_boxes_batch),
        "config": {
            "data_dir": str(args.data_dir),
            "checkpoint": str(resolved_checkpoint_paths[0]),
            "ensemble_checkpoints": [str(p) for p in resolved_checkpoint_paths[1:]],
            "ensemble_size": int(resolved_metadata.get("ensemble_size", 1)),
            "tta_flip": bool(args.tta_flip),
            "image_size": image_size,
            "threshold": threshold,
            "cam_method": args.cam_method,
            "cam_threshold": args.cam_threshold,
            "cam_min_area": args.cam_min_area,
            "cam_methods": cam_methods,
            "cam_threshold_grid": cam_thresholds,
            "cam_min_area_grid": cam_min_areas,
            "val_fraction": args.val_fraction,
            "seed": args.seed,
            "localization_checkpoint": str(resolved_checkpoint_paths[0]),
            "calibration_bins": int(args.calibration_bins),
            "threshold_grid_step": float(args.threshold_grid_step),
            "recall_priority_min_precision": float(args.recall_priority_min_precision),
        },
        "artifacts": {
            "roc_curve_png": str(roc_img_path),
            "confusion_matrix_png": str(cm_img_path),
            "precision_recall_curve_png": str(pr_img_path),
            "calibration_curve_png": str(calibration_plot_path),
            "threshold_tradeoffs_png": str(threshold_plot_path),
            "threshold_tradeoffs_csv": str(threshold_csv_path),
            "threshold_tradeoffs_json": str(threshold_json_path),
            "calibration_metrics_json": str(calibration_json_path),
            "cam_config_ranking_json": str(cam_ranking_path),
            "best_localization_config_json": str(best_cam_path),
        },
        "samples": sample_rows,
    }
    metrics_path = save_json(out_dir / "metrics.json", metrics_payload)

    report_md = generate_markdown_report(
        run_name=run_id,
        config=metrics_payload["config"],
        cls_metrics=cls,
        loc_metrics=loc,
        sample_rows=sample_rows[:100],
        artifacts=metrics_payload.get("artifacts"),
    )
    report_path = save_markdown_report(report_md, out_dir / "report.md")

    logger.info("Metrics saved to %s", metrics_path)
    logger.info("Report saved to %s", report_path)
    logger.info(
        "AUC=%.4f Sensitivity=%.4f Specificity=%.4f MeanIoU=%.4f | BestCAM=%s thr=%.2f min_area=%d",
        cls.get("auc", float("nan")),
        cls.get("sensitivity", float("nan")),
        cls.get("specificity", float("nan")),
        loc.get("mean_iou", float("nan")),
        str(best_localization["cam_method"]),
        float(best_localization["cam_threshold"]),
        int(best_localization["cam_min_area"]),
    )


if __name__ == "__main__":
    main()
