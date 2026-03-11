from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT_STR = str(PROJECT_ROOT)
if PROJECT_ROOT_STR in sys.path:
    sys.path.remove(PROJECT_ROOT_STR)
sys.path.insert(0, PROJECT_ROOT_STR)

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.rsna_dataset import RSNADataset, load_rsna_labels, rsna_collate_fn
from src.data.transforms import RSNATransform
from src.eval.metrics import (
    auc_from_curve,
    binary_auc,
    classification_metrics,
    confusion_matrix_counts,
    optimize_threshold_for_f1,
    precision_recall_curve_points,
    roc_curve_points,
)
from src.eval.plotting import (
    plot_confusion_matrix,
    plot_hparam_leaderboard,
    plot_mean_loss_auc_curves,
    plot_mean_pr_curve,
    plot_mean_roc_curve,
)
from src.models.classifier import PneumoniaClassifier
from src.utils.config import get_device, seed_everything
from src.utils.io import save_json, timestamp_id
from src.utils.logging import get_logger


logger = get_logger("tune")


def parse_float_list(text: str) -> list[float]:
    values = [x.strip() for x in text.split(",") if x.strip()]
    return [float(v) for v in values]


def parse_int_list(text: str) -> list[int]:
    values = [x.strip() for x in text.split(",") if x.strip()]
    return [int(v) for v in values]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Random-search hyperparameter tuning with stratified CV for ResNet50 pneumonia classification"
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/tuning"))
    parser.add_argument("--seed", type=int, default=42)

    # Requested random-search space.
    parser.add_argument("--lr-values", type=str, default="1e-5,3e-5,1e-4,3e-4")
    parser.add_argument("--batch-sizes", type=str, default="16,32")
    parser.add_argument("--weight-decays", type=str, default="0,1e-5,1e-4")
    parser.add_argument("--max-trials", type=int, default=8)

    parser.add_argument("--tuning-folds", type=int, default=3)
    parser.add_argument("--final-folds", type=int, default=5)
    parser.add_argument("--max-epochs", type=int, default=12)
    parser.add_argument("--final-epochs", type=int, default=12)
    parser.add_argument("--early-stopping-patience", type=int, default=3)

    parser.add_argument("--optimizer", type=str, default="adamw", choices=["adam", "adamw", "sgd"])
    parser.add_argument("--momentum", type=float, default=0.9, help="Used for SGD optimizer")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--train-augment-policy", type=str, default="basic", choices=["off", "basic", "moderate"])
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--init-checkpoint", type=Path, default=None)

    parser.add_argument(
        "--tuning-head-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Freeze backbone during hyperparameter tuning",
    )
    parser.add_argument(
        "--final-head-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Freeze backbone during final 5-fold CV (resource-friendly default)",
    )

    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--persistent-workers", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--amp", type=str, default="auto", choices=["auto", "off", "bf16", "fp16"])
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--channels-last", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--torch-compile", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--compile-mode", type=str, default="max-autotune")
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)

    return parser.parse_args()


def format_duration(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m}m {s}s"
    if m > 0:
        return f"{m}m {s}s"
    return f"{s}s"


def resolve_device(device_arg: str) -> torch.device:
    key = device_arg.lower()
    if key == "auto":
        return get_device()
    if key == "cpu":
        return torch.device("cpu")
    if key == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        raise RuntimeError("Requested mps but MPS is unavailable")
    if key == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        raise RuntimeError("Requested cuda but CUDA is unavailable")
    raise ValueError(f"Unsupported device: {device_arg}")


def resolve_amp(device: torch.device, amp_mode: str) -> tuple[bool, torch.dtype | None, bool]:
    if device.type != "cuda":
        return False, None, False

    key = amp_mode.lower()
    if key == "off":
        return False, None, False
    if key in {"auto", "bf16"}:
        return True, torch.bfloat16, False
    if key == "fp16":
        return True, torch.float16, True
    raise ValueError(f"Unsupported amp mode: {amp_mode}")


def move_images(images: torch.Tensor, device: torch.device, non_blocking: bool, use_channels_last: bool) -> torch.Tensor:
    if use_channels_last and images.ndim == 4:
        return images.to(device, non_blocking=non_blocking, memory_format=torch.channels_last)
    return images.to(device, non_blocking=non_blocking)


def build_optimizer(name: str, params, lr: float, weight_decay: float, momentum: float) -> torch.optim.Optimizer:
    key = name.lower()
    if key == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if key == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if key == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=True)
    raise ValueError(f"Unsupported optimizer: {name}")


def maybe_load_init_checkpoint(model: nn.Module, init_checkpoint: Path | None) -> None:
    if init_checkpoint is None:
        return
    ckpt_path = Path(init_checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Init checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location="cpu")
    state_dict = payload["model_state_dict"] if "model_state_dict" in payload else payload
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    logger.info("Warm-started from %s", ckpt_path)
    if missing:
        logger.warning("Init checkpoint missing keys (first 10): %s", missing[:10])
    if unexpected:
        logger.warning("Init checkpoint unexpected keys (first 10): %s", unexpected[:10])


def stratified_kfold_indices(labels: np.ndarray, n_splits: int, seed: int) -> list[np.ndarray]:
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")

    labels = np.asarray(labels, dtype=np.int32)
    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]

    if len(pos_idx) < n_splits or len(neg_idx) < n_splits:
        raise ValueError(
            f"Not enough class samples for stratified {n_splits}-fold split: positives={len(pos_idx)} negatives={len(neg_idx)}"
        )

    rng = np.random.default_rng(seed)
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    folds: list[list[int]] = [[] for _ in range(n_splits)]
    for i, idx in enumerate(pos_idx):
        folds[i % n_splits].append(int(idx))
    for i, idx in enumerate(neg_idx):
        folds[i % n_splits].append(int(idx))

    return [np.array(sorted(fold), dtype=np.int64) for fold in folds]


def compute_pos_weight(train_labels: np.ndarray) -> float:
    positives = max(int(np.sum(train_labels == 1)), 1)
    negatives = max(int(np.sum(train_labels == 0)), 1)
    return negatives / positives


def build_loaders(
    image_dir: Path,
    labels_csv: Path,
    patient_ids: list[str],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    image_size: int,
    train_augment_policy: str,
    batch_size: int,
    num_workers: int,
    prefetch_factor: int,
    persistent_workers: bool,
    pin_memory: bool,
) -> tuple[DataLoader, DataLoader, np.ndarray, list[str], list[str]]:
    train_ids = [patient_ids[int(i)] for i in train_idx]
    val_ids = [patient_ids[int(i)] for i in val_idx]

    train_ds = RSNADataset(
        image_dir=image_dir,
        labels_csv=labels_csv,
        patient_ids=train_ids,
        transform=RSNATransform(image_size=image_size, augment=True, augment_policy=train_augment_policy),
    )
    val_ds = RSNADataset(
        image_dir=image_dir,
        labels_csv=labels_csv,
        patient_ids=val_ids,
        transform=RSNATransform(image_size=image_size, augment=False),
    )

    loader_common: dict[str, Any] = {
        "batch_size": int(batch_size),
        "num_workers": int(num_workers),
        "pin_memory": bool(pin_memory),
        "collate_fn": rsna_collate_fn,
        "persistent_workers": bool(persistent_workers and num_workers > 0),
    }
    if num_workers > 0:
        loader_common["prefetch_factor"] = int(prefetch_factor)

    train_loader = DataLoader(train_ds, shuffle=True, **loader_common)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_common)

    # Extract labels aligned with train_ids for class weighting.
    train_labels = np.array([int(train_ds.label_map[pid].label) for pid in train_ids], dtype=np.int32)
    return train_loader, val_loader, train_labels, train_ids, val_ids


def run_train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype | None,
    scaler: torch.cuda.amp.GradScaler,
    non_blocking: bool,
    use_channels_last: bool,
) -> tuple[float, list[int], list[float]]:
    model.train()
    total_loss = 0.0
    n = 0
    y_true: list[int] = []
    y_prob: list[float] = []

    for batch in loader:
        images = move_images(batch["image"], device, non_blocking=non_blocking, use_channels_last=use_channels_last)
        labels = batch["label"].to(device, non_blocking=non_blocking)

        optimizer.zero_grad(set_to_none=True)
        if amp_enabled and amp_dtype is not None:
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=True):
                logits = model(images)
                loss = criterion(logits, labels)
        else:
            logits = model(images)
            loss = criterion(logits, labels)

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        probs = torch.sigmoid(logits.float())
        total_loss += float(loss.item()) * labels.size(0)
        n += labels.size(0)

        y_true.extend(labels.int().detach().cpu().tolist())
        y_prob.extend(probs.detach().cpu().tolist())

    return total_loss / max(n, 1), y_true, y_prob


@torch.no_grad()
def run_eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype | None,
    non_blocking: bool,
    use_channels_last: bool,
) -> tuple[float, list[int], list[float]]:
    model.eval()
    total_loss = 0.0
    n = 0
    y_true: list[int] = []
    y_prob: list[float] = []

    for batch in loader:
        images = move_images(batch["image"], device, non_blocking=non_blocking, use_channels_last=use_channels_last)
        labels = batch["label"].to(device, non_blocking=non_blocking)

        if amp_enabled and amp_dtype is not None:
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=True):
                logits = model(images)
                loss = criterion(logits, labels)
        else:
            logits = model(images)
            loss = criterion(logits, labels)

        probs = torch.sigmoid(logits.float())
        total_loss += float(loss.item()) * labels.size(0)
        n += labels.size(0)

        y_true.extend(labels.int().detach().cpu().tolist())
        y_prob.extend(probs.detach().cpu().tolist())

    return total_loss / max(n, 1), y_true, y_prob


def train_one_fold(
    fold_dir: Path,
    image_dir: Path,
    labels_csv: Path,
    patient_ids: list[str],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    cfg: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype | None,
    use_scaler: bool,
    max_epochs: int,
    head_only: bool,
    fold_seed: int,
    phase_name: str,
    trial_id: int,
    fold_idx: int,
    total_folds: int,
) -> dict[str, Any]:
    seed_everything(fold_seed, deterministic=args.deterministic)

    train_loader, val_loader, train_labels, train_ids, val_ids = build_loaders(
        image_dir=image_dir,
        labels_csv=labels_csv,
        patient_ids=patient_ids,
        train_idx=train_idx,
        val_idx=val_idx,
        image_size=args.image_size,
        train_augment_policy=args.train_augment_policy,
        batch_size=int(cfg["batch_size"]),
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        persistent_workers=args.persistent_workers,
        pin_memory=device.type == "cuda",
    )

    base_model = PneumoniaClassifier(backbone_name="resnet50", pretrained=args.pretrained).to(device)
    maybe_load_init_checkpoint(base_model, args.init_checkpoint)

    if head_only:
        base_model.freeze_backbone()
    else:
        base_model.unfreeze_all()

    use_channels_last = bool(args.channels_last and device.type == "cuda")
    if use_channels_last:
        base_model = base_model.to(memory_format=torch.channels_last)

    model: nn.Module = base_model
    if args.torch_compile and hasattr(torch, "compile") and device.type == "cuda":
        try:
            model = torch.compile(base_model, mode=args.compile_mode)
        except Exception as exc:
            logger.warning("torch.compile failed on fold %s, continuing without compile: %s", fold_dir.name, exc)
            model = base_model

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable parameters found")

    pos_weight = torch.tensor([compute_pos_weight(train_labels)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = build_optimizer(
        name=args.optimizer,
        params=trainable_params,
        lr=float(cfg["lr"]),
        weight_decay=float(cfg["weight_decay"]),
        momentum=args.momentum,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)

    non_blocking = device.type == "cuda"
    best_state: dict[str, torch.Tensor] | None = None
    best_auc = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    history: list[dict[str, float]] = []
    fold_start_time = time.time()

    for epoch in range(1, int(max_epochs) + 1):
        epoch_start_time = time.time()
        train_loss, train_y_true, train_y_prob = run_train_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            scaler=scaler,
            non_blocking=non_blocking,
            use_channels_last=use_channels_last,
        )
        val_loss, val_y_true, val_y_prob = run_eval_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            non_blocking=non_blocking,
            use_channels_last=use_channels_last,
        )

        train_auc = binary_auc(np.array(train_y_true, dtype=np.int32), np.array(train_y_prob, dtype=np.float32))
        val_metrics = classification_metrics(val_y_true, val_y_prob, threshold=0.5)
        val_auc = float(val_metrics.get("auc", float("nan")))

        history_row = {
            "epoch": float(epoch),
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "train_auc": float(train_auc),
            "val_auc": float(val_auc),
            "val_accuracy": float(val_metrics.get("accuracy", float("nan"))),
            "val_f1": float(val_metrics.get("f1", float("nan"))),
            "val_precision": float(val_metrics.get("precision", float("nan"))),
            "val_recall": float(val_metrics.get("recall", float("nan"))),
        }
        history.append(history_row)

        scheduler.step(val_auc if val_auc == val_auc else 0.0)

        improved = val_auc == val_auc and (val_auc > (best_auc + 1e-6))
        if improved:
            best_auc = float(val_auc)
            best_epoch = epoch
            best_state = copy.deepcopy(base_model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        epoch_sec = time.time() - epoch_start_time
        elapsed_fold = time.time() - fold_start_time
        avg_epoch_sec = elapsed_fold / max(epoch, 1)
        eta_fold = avg_epoch_sec * max(int(max_epochs) - epoch, 0)
        print(
            "QCXAI_EPOCH "
            f"phase={phase_name} trial={trial_id} fold={fold_idx}/{total_folds} "
            f"epoch={epoch}/{int(max_epochs)} train_loss={train_loss:.6f} val_loss={val_loss:.6f} "
            f"train_auc={float(train_auc):.6f} val_auc={float(val_auc):.6f} best_auc={float(best_auc):.6f} "
            f"epoch_time={epoch_sec:.1f}s elapsed_fold={format_duration(elapsed_fold)} eta_fold={format_duration(eta_fold)}",
            flush=True,
        )

        if epochs_without_improvement >= int(args.early_stopping_patience):
            print(
                "QCXAI_EARLY_STOP "
                f"phase={phase_name} trial={trial_id} fold={fold_idx}/{total_folds} "
                f"epoch={epoch} patience={int(args.early_stopping_patience)} best_epoch={best_epoch} best_auc={float(best_auc):.6f}",
                flush=True,
            )
            break

    if best_state is not None:
        base_model.load_state_dict(best_state)

    # Final validation probabilities from restored-best weights.
    _, final_y_true, final_y_prob = run_eval_epoch(
        model=base_model,
        loader=val_loader,
        criterion=criterion,
        device=device,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
        non_blocking=non_blocking,
        use_channels_last=use_channels_last,
    )

    final_metrics_05 = classification_metrics(final_y_true, final_y_prob, threshold=0.5)

    fold_dir.mkdir(parents=True, exist_ok=True)
    history_path = save_json(fold_dir / "history.json", {"history": history, "best_epoch": best_epoch, "best_auc": best_auc})

    ckpt_path = fold_dir / "best_model.pt"
    torch.save(
        {
            "model_state_dict": base_model.state_dict(),
            "backbone": "resnet50",
            "image_size": args.image_size,
            "threshold": 0.5,
            "val_metrics": final_metrics_05,
            "config": cfg,
            "head_only": bool(head_only),
            "best_epoch": int(best_epoch),
        },
        ckpt_path,
    )

    return {
        "history": history,
        "epochs_ran": int(len(history)),
        "best_epoch": int(best_epoch),
        "best_val_auc": float(best_auc),
        "val_ids": val_ids,
        "y_true": [int(v) for v in final_y_true],
        "y_prob": [float(v) for v in final_y_prob],
        "metrics_at_0_5": final_metrics_05,
        "history_path": str(history_path),
        "checkpoint_path": str(ckpt_path),
    }


def sample_random_trials(lr_values: list[float], batch_sizes: list[int], weight_decays: list[float], max_trials: int, seed: int) -> list[dict[str, Any]]:
    pool = list(itertools.product(sorted(set(lr_values)), sorted(set(batch_sizes)), sorted(set(weight_decays))))
    if not pool:
        return []

    rng = np.random.default_rng(seed)
    n = min(int(max_trials), len(pool))
    indices = rng.choice(len(pool), size=n, replace=False)
    trials: list[dict[str, Any]] = []
    for i, idx in enumerate(indices, start=1):
        lr, bs, wd = pool[int(idx)]
        trials.append(
            {
                "trial_id": i,
                "lr": float(lr),
                "batch_size": int(bs),
                "weight_decay": float(wd),
            }
        )
    return trials


def make_train_val_indices_for_fold(folds: list[np.ndarray], fold_idx: int) -> tuple[np.ndarray, np.ndarray]:
    val_idx = folds[fold_idx]
    train_parts = [folds[i] for i in range(len(folds)) if i != fold_idx]
    train_idx = np.concatenate(train_parts, axis=0)
    return train_idx, val_idx


def interpolate_curve(x: np.ndarray, y: np.ndarray, grid: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    order = np.argsort(x)
    x_sorted = x[order]
    y_sorted = y[order]
    x_unique, idx = np.unique(x_sorted, return_index=True)
    y_unique = y_sorted[idx]
    if x_unique.size == 1:
        return np.full_like(grid, fill_value=float(y_unique[0]), dtype=np.float32)
    return np.interp(grid, x_unique, y_unique).astype(np.float32)


def run_cv_for_config(
    run_dir: Path,
    phase_name: str,
    cfg: dict[str, Any],
    patient_ids: list[str],
    labels: np.ndarray,
    folds: list[np.ndarray],
    args: argparse.Namespace,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype | None,
    use_scaler: bool,
    max_epochs: int,
    head_only: bool,
) -> dict[str, Any]:
    image_dir = args.data_dir / "stage_2_train_images"
    labels_csv = args.data_dir / "stage_2_train_labels.csv"

    fold_outputs: list[dict[str, Any]] = []
    cv_start_time = time.time()
    fold_durations: list[float] = []
    for fold_i in range(len(folds)):
        fold_start_time = time.time()
        train_idx, val_idx = make_train_val_indices_for_fold(folds, fold_i)
        fold_dir = run_dir / phase_name / f"fold_{fold_i + 1:02d}"

        result = train_one_fold(
            fold_dir=fold_dir,
            image_dir=image_dir,
            labels_csv=labels_csv,
            patient_ids=patient_ids,
            train_idx=train_idx,
            val_idx=val_idx,
            cfg=cfg,
            args=args,
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            use_scaler=use_scaler,
            max_epochs=max_epochs,
            head_only=head_only,
            fold_seed=args.seed + 1000 + fold_i,
            phase_name=phase_name,
            trial_id=int(cfg.get("trial_id", 0)),
            fold_idx=fold_i + 1,
            total_folds=len(folds),
        )
        fold_outputs.append(result)

        fold_sec = time.time() - fold_start_time
        fold_durations.append(fold_sec)
        elapsed_cv = time.time() - cv_start_time
        avg_fold_sec = sum(fold_durations) / max(len(fold_durations), 1)
        remaining_folds = max(len(folds) - (fold_i + 1), 0)
        eta_cv = avg_fold_sec * remaining_folds

        print(
            f"QCXAI_{phase_name.upper()}_FOLD_END "
            f"fold={fold_i + 1} total={len(folds)} best_val_auc={result['best_val_auc']:.6f} "
            f"epochs_ran={int(result.get('epochs_ran', 0))} fold_time={format_duration(fold_sec)} "
            f"elapsed_cv={format_duration(elapsed_cv)} eta_cv={format_duration(eta_cv)}",
            flush=True,
        )

    return {"folds": fold_outputs}


def summarize_trial(trial_cfg: dict[str, Any], fold_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    aucs = [float(f["best_val_auc"]) for f in fold_outputs]
    f1s = [float(f["metrics_at_0_5"].get("f1", float("nan"))) for f in fold_outputs]
    accs = [float(f["metrics_at_0_5"].get("accuracy", float("nan"))) for f in fold_outputs]
    return {
        "trial_id": int(trial_cfg["trial_id"]),
        "lr": float(trial_cfg["lr"]),
        "batch_size": int(trial_cfg["batch_size"]),
        "weight_decay": float(trial_cfg["weight_decay"]),
        "mean_val_auc": float(np.nanmean(aucs)),
        "std_val_auc": float(np.nanstd(aucs)),
        "mean_val_f1": float(np.nanmean(f1s)),
        "std_val_f1": float(np.nanstd(f1s)),
        "mean_val_accuracy": float(np.nanmean(accs)),
        "std_val_accuracy": float(np.nanstd(accs)),
    }


def finalize_five_fold_report(run_dir: Path, best_cfg: dict[str, Any], final_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    all_y_true: list[int] = []
    all_y_prob: list[float] = []
    for fold in final_outputs:
        all_y_true.extend([int(v) for v in fold["y_true"]])
        all_y_prob.extend([float(v) for v in fold["y_prob"]])

    threshold_info = optimize_threshold_for_f1(all_y_true, all_y_prob)
    optimal_threshold = float(threshold_info["threshold"])

    fold_metric_rows: list[dict[str, float]] = []
    histories_by_fold: list[list[dict[str, Any]]] = []
    roc_grids: list[np.ndarray] = []
    pr_grids: list[np.ndarray] = []
    auc_values: list[float] = []
    ap_values: list[float] = []

    fpr_grid = np.linspace(0.0, 1.0, 201, dtype=np.float32)
    recall_grid = np.linspace(0.0, 1.0, 201, dtype=np.float32)

    for fold_i, fold in enumerate(final_outputs, start=1):
        y_true = fold["y_true"]
        y_prob = fold["y_prob"]

        metrics_thr = classification_metrics(y_true, y_prob, threshold=optimal_threshold)
        fold_metric_rows.append(
            {
                "fold": float(fold_i),
                "accuracy": float(metrics_thr.get("accuracy", float("nan"))),
                "auc": float(metrics_thr.get("auc", float("nan"))),
                "f1": float(metrics_thr.get("f1", float("nan"))),
            }
        )
        histories_by_fold.append(fold["history"])

        fpr, tpr, _ = roc_curve_points(y_true, y_prob)
        tpr_i = interpolate_curve(fpr, tpr, fpr_grid)
        roc_grids.append(tpr_i)
        auc_values.append(float(binary_auc(np.array(y_true, dtype=np.int32), np.array(y_prob, dtype=np.float32))))

        recall, precision, _ = precision_recall_curve_points(y_true, y_prob)
        prec_i = interpolate_curve(recall, precision, recall_grid)
        pr_grids.append(prec_i)
        ap_values.append(float(auc_from_curve(recall, precision)))

    metric_df = pd.DataFrame(fold_metric_rows)

    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    loss_auc_plot = plot_mean_loss_auc_curves(histories_by_fold, plots_dir / "final_loss_auc_curves.png")

    tpr_stack = np.vstack(roc_grids) if roc_grids else np.zeros((1, fpr_grid.shape[0]), dtype=np.float32)
    mean_roc_plot = plot_mean_roc_curve(
        fpr_grid=fpr_grid,
        tpr_mean=tpr_stack.mean(axis=0),
        tpr_std=tpr_stack.std(axis=0),
        auc_mean=float(np.nanmean(auc_values)),
        auc_std=float(np.nanstd(auc_values)),
        path=plots_dir / "final_mean_roc_curve.png",
    )

    prec_stack = np.vstack(pr_grids) if pr_grids else np.zeros((1, recall_grid.shape[0]), dtype=np.float32)
    mean_pr_plot = plot_mean_pr_curve(
        recall_grid=recall_grid,
        precision_mean=prec_stack.mean(axis=0),
        precision_std=prec_stack.std(axis=0),
        ap_mean=float(np.nanmean(ap_values)),
        ap_std=float(np.nanstd(ap_values)),
        path=plots_dir / "final_mean_pr_curve.png",
    )

    cm = confusion_matrix_counts(all_y_true, all_y_prob, threshold=optimal_threshold)
    cm_plot = plot_confusion_matrix(cm, plots_dir / "final_confusion_matrix.png")

    mean_std_metrics = {
        "accuracy_mean": float(metric_df["accuracy"].mean()),
        "accuracy_std": float(metric_df["accuracy"].std(ddof=0)),
        "auc_mean": float(metric_df["auc"].mean()),
        "auc_std": float(metric_df["auc"].std(ddof=0)),
        "f1_mean": float(metric_df["f1"].mean()),
        "f1_std": float(metric_df["f1"].std(ddof=0)),
    }

    oof_csv_path = run_dir / "final_oof_predictions.csv"
    with oof_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "y_true", "y_prob"])
        for i, (y_t, y_p) in enumerate(zip(all_y_true, all_y_prob)):
            writer.writerow([i, int(y_t), float(y_p)])

    summary = {
        "model_architecture": "resnet50",
        "selected_hyperparameters": {
            "learning_rate": float(best_cfg["lr"]),
            "batch_size": int(best_cfg["batch_size"]),
            "weight_decay": float(best_cfg["weight_decay"]),
            "optimizer": "adamw",
        },
        "optimal_threshold": float(optimal_threshold),
        "mean_std_metrics": mean_std_metrics,
        "fold_metrics": fold_metric_rows,
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
            "matrix": cm.tolist(),
        },
        "artifacts": {
            "loss_auc_curve": str(loss_auc_plot),
            "mean_roc_curve": str(mean_roc_plot),
            "mean_pr_curve": str(mean_pr_plot),
            "confusion_matrix": str(cm_plot),
            "oof_predictions_csv": str(oof_csv_path),
        },
    }
    return summary


def main() -> None:
    args = parse_args()
    seed_everything(args.seed, deterministic=args.deterministic)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.max_epochs > 12:
        logger.warning("Requested max_epochs=%s; capping to 12 per requirement.", args.max_epochs)
        args.max_epochs = 12
    if args.final_epochs > 12:
        logger.warning("Requested final_epochs=%s; capping to 12 per requirement.", args.final_epochs)
        args.final_epochs = 12

    if args.data_dir is None:
        raise ValueError("--data-dir is required")

    image_dir = args.data_dir / "stage_2_train_images"
    labels_csv = args.data_dir / "stage_2_train_labels.csv"
    if not image_dir.exists():
        raise FileNotFoundError(f"Missing train image directory: {image_dir}")
    if not labels_csv.exists():
        raise FileNotFoundError(f"Missing labels csv: {labels_csv}")

    label_map, _ = load_rsna_labels(labels_csv)
    patient_ids = sorted(label_map.keys())
    labels = np.array([int(label_map[pid].label) for pid in patient_ids], dtype=np.int32)

    device = resolve_device(args.device)
    logger.info("Using device: %s", device)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(args.tf32)
        torch.backends.cudnn.allow_tf32 = bool(args.tf32)
        torch.set_float32_matmul_precision("high")

    amp_enabled, amp_dtype, use_scaler = resolve_amp(device, args.amp)

    lr_values = parse_float_list(args.lr_values)
    batch_sizes = parse_int_list(args.batch_sizes)
    weight_decays = parse_float_list(args.weight_decays)

    trials = sample_random_trials(
        lr_values=lr_values,
        batch_sizes=batch_sizes,
        weight_decays=weight_decays,
        max_trials=args.max_trials,
        seed=args.seed,
    )
    if not trials:
        raise RuntimeError("No trials generated; check search-space arguments")

    run_id = timestamp_id("tune")
    run_dir = args.output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    search_config = {
        "data_dir": str(args.data_dir),
        "model_architecture": "resnet50",
        "search_method": "random",
        "search_space": {
            "learning_rate": lr_values,
            "batch_size": batch_sizes,
            "weight_decay": weight_decays,
        },
        "n_trials": len(trials),
        "tuning_folds": args.tuning_folds,
        "final_folds": args.final_folds,
        "max_epochs_per_fold": min(args.max_epochs, 12),
        "final_epochs": int(args.final_epochs),
        "early_stopping_patience": int(args.early_stopping_patience),
        "tuning_head_only": bool(args.tuning_head_only),
        "final_head_only": bool(args.final_head_only),
        "optimizer": args.optimizer,
        "pretrained": bool(args.pretrained),
        "image_size": int(args.image_size),
        "train_augment_policy": args.train_augment_policy,
        "seed": int(args.seed),
    }
    save_json(run_dir / "search_config.json", search_config)

    tuning_folds = stratified_kfold_indices(labels=labels, n_splits=args.tuning_folds, seed=args.seed)

    trial_summaries: list[dict[str, Any]] = []
    trial_details: list[dict[str, Any]] = []

    for trial in trials:
        trial_id = int(trial["trial_id"])
        cfg = {
            "trial_id": int(trial_id),
            "lr": float(trial["lr"]),
            "batch_size": int(trial["batch_size"]),
            "weight_decay": float(trial["weight_decay"]),
        }

        print(
            "QCXAI_TRIAL_START "
            f"trial={trial_id} total={len(trials)} "
            f"lr={cfg['lr']} batch_size={cfg['batch_size']} weight_decay={cfg['weight_decay']}",
            flush=True,
        )

        trial_dir = run_dir / f"trial_{trial_id:03d}"
        trial_dir.mkdir(parents=True, exist_ok=True)

        trial_start_time = time.time()
        cv_out = run_cv_for_config(
            run_dir=trial_dir,
            phase_name="tuning_cv",
            cfg=cfg,
            patient_ids=patient_ids,
            labels=labels,
            folds=tuning_folds,
            args=args,
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            use_scaler=use_scaler,
            max_epochs=min(args.max_epochs, 12),
            head_only=bool(args.tuning_head_only),
        )
        folds_out = cv_out["folds"]

        trial_summary = summarize_trial({"trial_id": trial_id, **cfg}, folds_out)
        trial_summaries.append(trial_summary)
        trial_details.append({"trial_id": trial_id, "config": cfg, "folds": folds_out})

        save_json(trial_dir / "trial_summary.json", trial_summary)
        trial_sec = time.time() - trial_start_time

        print(
            f"QCXAI_TRIAL_END trial={trial_id} total={len(trials)} status=ok "
            f"best_val_auc={trial_summary['mean_val_auc']:.6f} trial_time={format_duration(trial_sec)}",
            flush=True,
        )

    leaderboard_df = pd.DataFrame(trial_summaries).sort_values("mean_val_auc", ascending=False)
    leaderboard_path = run_dir / "leaderboard.csv"
    leaderboard_df.to_csv(leaderboard_path, index=False)

    leaderboard_plot = None
    if not leaderboard_df.empty:
        leaderboard_plot = plot_hparam_leaderboard(leaderboard_df.rename(columns={"mean_val_auc": "best_val_auc"}), "best_val_auc", run_dir / "leaderboard_auc.png")

    if leaderboard_df.empty:
        raise RuntimeError("No successful trials found")

    best_row = leaderboard_df.iloc[0].to_dict()
    best_cfg = {
        "lr": float(best_row["lr"]),
        "batch_size": int(best_row["batch_size"]),
        "weight_decay": float(best_row["weight_decay"]),
    }

    print("QCXAI_FINAL_CV_START", flush=True)
    final_folds = stratified_kfold_indices(labels=labels, n_splits=args.final_folds, seed=args.seed + 99)
    final_cv_out = run_cv_for_config(
        run_dir=run_dir,
        phase_name="final_cv",
        cfg=best_cfg,
        patient_ids=patient_ids,
        labels=labels,
        folds=final_folds,
        args=args,
        device=device,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
        use_scaler=use_scaler,
        max_epochs=int(args.final_epochs),
        head_only=bool(args.final_head_only),
    )

    final_summary = finalize_five_fold_report(
        run_dir=run_dir,
        best_cfg=best_cfg,
        final_outputs=final_cv_out["folds"],
    )
    final_summary_path = save_json(run_dir / "final_cv_summary.json", final_summary)
    print("QCXAI_FINAL_CV_END", flush=True)

    tuning_results = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "model_architecture": "resnet50",
        "n_trials": int(len(trials)),
        "leaderboard_csv": str(leaderboard_path),
        "leaderboard_plot": str(leaderboard_plot) if leaderboard_plot else None,
        "best_trial": best_row,
        "selected_hyperparameters": {
            "learning_rate": float(best_cfg["lr"]),
            "batch_size": int(best_cfg["batch_size"]),
            "weight_decay": float(best_cfg["weight_decay"]),
            "optimizer": args.optimizer,
        },
        "final_cv_summary": str(final_summary_path),
    }
    save_json(run_dir / "tuning_results.json", tuning_results)

    logger.info("Tuning run complete: %s", run_dir)
    logger.info(
        "Best trial -> lr=%s batch_size=%s weight_decay=%s mean_val_auc=%.4f",
        best_cfg["lr"],
        best_cfg["batch_size"],
        best_cfg["weight_decay"],
        float(best_row.get("mean_val_auc", float("nan"))),
    )
    logger.info("Final CV summary: %s", final_summary_path)


if __name__ == "__main__":
    main()
