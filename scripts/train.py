from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT_STR = str(PROJECT_ROOT)
if PROJECT_ROOT_STR in sys.path:
    sys.path.remove(PROJECT_ROOT_STR)
sys.path.insert(0, PROJECT_ROOT_STR)

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.rsna_dataset import build_train_val_datasets, rsna_collate_fn
from src.eval.metrics import classification_metrics, optimize_threshold_for_f1
from src.models.classifier import PneumoniaClassifier
from src.utils.config import get_device, seed_everything
from src.utils.io import save_json
from src.utils.logging import get_logger


logger = get_logger("train")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train pneumonia classifier (Option A: CAM localization)")
    parser.add_argument("--data-dir", type=Path, required=True, help="RSNA root containing train images + labels CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--backbone", type=str, default="resnet50", choices=["resnet50"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "adamw", "sgd"])
    parser.add_argument("--momentum", type=float, default=0.9, help="Used only for SGD optimizer")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--persistent-workers", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--head-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Freeze backbone and train only classification head.",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Optional checkpoint path to warm-start model weights before training",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--early-stopping-patience", type=int, default=3, help="0 disables early stopping.")
    parser.add_argument("--early-stopping-min-delta", type=float, default=1e-6)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])

    # Performance controls (especially useful on Hopper GPUs such as H200)
    parser.add_argument("--amp", type=str, default="auto", choices=["auto", "off", "bf16", "fp16"])
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--channels-last", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--torch-compile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile-mode", type=str, default="max-autotune")
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--train-augment-policy", type=str, default="basic", choices=["off", "basic", "moderate"])
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    device_arg = device_arg.lower()
    if device_arg == "auto":
        return get_device()
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        raise RuntimeError("Requested device 'mps' but MPS is not available in this PyTorch build/runtime.")
    if device_arg == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        raise RuntimeError("Requested device 'cuda' but CUDA is not available.")
    raise ValueError(f"Unsupported device value: {device_arg}")


def resolve_amp(device: torch.device, amp_mode: str) -> tuple[bool, torch.dtype | None, bool]:
    """
    Returns:
        amp_enabled, amp_dtype, use_grad_scaler
    """
    if device.type != "cuda":
        return False, None, False

    mode = amp_mode.lower()
    if mode == "off":
        return False, None, False
    if mode in {"auto", "bf16"}:
        return True, torch.bfloat16, False
    if mode == "fp16":
        return True, torch.float16, True
    raise ValueError(f"Unsupported amp mode: {amp_mode}")


def move_images(
    images: torch.Tensor,
    device: torch.device,
    non_blocking: bool,
    use_channels_last: bool,
) -> torch.Tensor:
    if use_channels_last and images.ndim == 4:
        return images.to(device, non_blocking=non_blocking, memory_format=torch.channels_last)
    return images.to(device, non_blocking=non_blocking)


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float,
    amp_enabled: bool,
    amp_dtype: torch.dtype | None,
    non_blocking: bool,
    use_channels_last: bool,
    return_predictions: bool = False,
) -> tuple[float, dict[str, float]] | tuple[float, dict[str, float], list[int], list[float]]:
    model.eval()
    total_loss = 0.0
    n = 0
    y_true: list[int] = []
    y_prob: list[float] = []

    for batch in tqdm(loader, desc="validate", leave=False):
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

        y_true.extend(labels.int().cpu().tolist())
        y_prob.extend(probs.cpu().tolist())

    metrics = classification_metrics(y_true, y_prob, threshold=threshold)
    avg_loss = total_loss / max(n, 1)
    if return_predictions:
        return avg_loss, metrics, y_true, y_prob
    return avg_loss, metrics


def train_epoch(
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
) -> float:
    model.train()
    total_loss = 0.0
    n = 0

    for batch in tqdm(loader, desc="train", leave=False):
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

        total_loss += float(loss.item()) * labels.size(0)
        n += labels.size(0)

    return total_loss / max(n, 1)


def compute_pos_weight(train_dataset) -> float:
    positives = 0
    total = 0
    for patient_id in train_dataset.patient_ids:
        positives += int(train_dataset.label_map[patient_id].label) if patient_id in train_dataset.label_map else 0
        total += 1
    negatives = max(total - positives, 1)
    positives = max(positives, 1)
    return negatives / positives


def build_optimizer(
    name: str,
    params,
    lr: float,
    weight_decay: float,
    momentum: float = 0.9,
) -> torch.optim.Optimizer:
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
    if "model_state_dict" in payload:
        state_dict = payload["model_state_dict"]
    else:
        state_dict = payload

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    logger.info("Warm-started model weights from %s", ckpt_path)
    if missing:
        logger.warning("Init checkpoint missing keys: %s", missing[:10])
    if unexpected:
        logger.warning("Init checkpoint unexpected keys: %s", unexpected[:10])


def main() -> None:
    args = parse_args()
    seed_everything(args.seed, deterministic=args.deterministic)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    logger.info("Using device: %s", device)

    if args.prefetch_factor < 1:
        raise ValueError("--prefetch-factor must be >= 1")

    # Enable Tensor Core pathways for throughput on NVIDIA GPUs.
    torch.set_float32_matmul_precision("high")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = args.tf32
        torch.backends.cudnn.allow_tf32 = args.tf32

    amp_enabled, amp_dtype, use_scaler = resolve_amp(device, args.amp)
    logger.info(
        (
            "Performance config | amp=%s amp_dtype=%s tf32=%s channels_last=%s torch_compile=%s "
            "deterministic=%s head_only=%s pretrained=%s"
        ),
        amp_enabled,
        str(amp_dtype),
        args.tf32,
        args.channels_last,
        args.torch_compile,
        args.deterministic,
        args.head_only,
        args.pretrained,
    )

    train_ds, val_ds = build_train_val_datasets(
        data_dir=args.data_dir,
        image_size=args.image_size,
        val_fraction=args.val_fraction,
        seed=args.seed,
        train_augment_policy=args.train_augment_policy,
    )

    non_blocking = device.type == "cuda"
    loader_common: dict[str, object] = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "collate_fn": rsna_collate_fn,
        "persistent_workers": bool(args.persistent_workers and args.num_workers > 0),
    }
    if args.num_workers > 0:
        loader_common["prefetch_factor"] = args.prefetch_factor

    train_loader = DataLoader(train_ds, shuffle=True, **loader_common)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_common)

    base_model = PneumoniaClassifier(backbone_name=args.backbone, pretrained=args.pretrained).to(device)
    maybe_load_init_checkpoint(base_model, args.init_checkpoint)
    if args.head_only:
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
            logger.info("torch.compile enabled with mode=%s", args.compile_mode)
        except Exception as exc:
            logger.warning("torch.compile failed, continuing without it: %s", exc)
            model = base_model

    pos_weight = torch.tensor([compute_pos_weight(train_ds)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable parameters found. Check --head-only / model setup.")

    optimizer = build_optimizer(
        name=args.optimizer,
        params=trainable_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
        momentum=args.momentum,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)

    best_auc = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    best_metrics_at_threshold_05: dict[str, float] = {}
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        print(f"QCXAI_EPOCH_START epoch={epoch} total={args.epochs}", flush=True)
        logger.info("Epoch %s/%s", epoch, args.epochs)

        train_loss = train_epoch(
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
        val_loss, val_metrics = evaluate_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            threshold=args.threshold,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            non_blocking=non_blocking,
            use_channels_last=use_channels_last,
        )
        val_auc = val_metrics.get("auc", float("nan"))
        scheduler.step(val_auc if val_auc == val_auc else 0.0)

        row = {
            "epoch": float(epoch),
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            **{f"val_{k}": float(v) for k, v in val_metrics.items()},
        }
        history.append(row)

        logger.info(
            "epoch=%s train_loss=%.4f val_loss=%.4f val_auc=%.4f val_sens=%.4f val_spec=%.4f",
            epoch,
            train_loss,
            val_loss,
            val_metrics.get("auc", float("nan")),
            val_metrics.get("sensitivity", float("nan")),
            val_metrics.get("specificity", float("nan")),
        )
        print(
            f"QCXAI_EPOCH_END epoch={epoch} total={args.epochs} "
            f"train_loss={train_loss:.6f} val_loss={val_loss:.6f} val_auc={float(val_auc):.6f}",
            flush=True,
        )

        improved = val_auc == val_auc and val_auc > (best_auc + float(args.early_stopping_min_delta))
        if improved:
            best_auc = val_auc
            best_epoch = epoch
            best_metrics_at_threshold_05 = val_metrics
            best_state_dict = copy.deepcopy(base_model.state_dict())
            epochs_without_improvement = 0
            ckpt_path = args.output_dir / "best_model.pt"
            torch.save(
                {
                    "model_state_dict": base_model.state_dict(),
                    "backbone": args.backbone,
                    "image_size": args.image_size,
                    "threshold": args.threshold,
                    "val_metrics": val_metrics,
                    "seed": args.seed,
                    "device": str(device),
                    "amp": args.amp,
                    "optimizer": args.optimizer,
                    "train_augment_policy": args.train_augment_policy,
                    "head_only": bool(args.head_only),
                    "best_epoch": int(best_epoch),
                },
                ckpt_path,
            )
            logger.info("Saved best checkpoint to %s", ckpt_path)
        else:
            epochs_without_improvement += 1

        if args.early_stopping_patience > 0 and epochs_without_improvement >= args.early_stopping_patience:
            logger.info(
                "Early stopping triggered at epoch=%s (patience=%s, best_epoch=%s, best_auc=%.4f)",
                epoch,
                args.early_stopping_patience,
                best_epoch,
                best_auc,
            )
            print(
                (
                    "QCXAI_EARLY_STOP "
                    f"epoch={epoch} patience={args.early_stopping_patience} "
                    f"best_epoch={best_epoch} best_auc={float(best_auc):.6f}"
                ),
                flush=True,
            )
            break

    if best_state_dict is not None:
        base_model.load_state_dict(best_state_dict)

    eval_best = evaluate_epoch(
        model=base_model,
        loader=val_loader,
        criterion=criterion,
        device=device,
        threshold=0.5,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
        non_blocking=non_blocking,
        use_channels_last=use_channels_last,
        return_predictions=True,
    )
    _, _, best_y_true, best_y_prob = eval_best
    threshold_info = optimize_threshold_for_f1(best_y_true, best_y_prob)
    optimal_threshold = float(threshold_info["threshold"])
    metrics_opt = classification_metrics(best_y_true, best_y_prob, threshold=optimal_threshold)

    final_ckpt_path = args.output_dir / "best_model.pt"
    torch.save(
        {
            "model_state_dict": base_model.state_dict(),
            "backbone": args.backbone,
            "image_size": args.image_size,
            "threshold": optimal_threshold,
            "val_metrics": metrics_opt,
            "val_metrics_at_0_5": best_metrics_at_threshold_05,
            "val_metrics_at_optimal_threshold": metrics_opt,
            "optimal_threshold": optimal_threshold,
            "best_epoch": int(best_epoch),
            "best_auc": float(best_auc),
            "seed": args.seed,
            "device": str(device),
            "amp": args.amp,
            "optimizer": args.optimizer,
            "train_augment_policy": args.train_augment_policy,
            "head_only": bool(args.head_only),
        },
        final_ckpt_path,
    )
    logger.info(
        "Saved final best checkpoint to %s | best_epoch=%s best_auc=%.4f optimal_threshold=%.3f",
        final_ckpt_path,
        best_epoch,
        best_auc,
        optimal_threshold,
    )

    history_path = args.output_dir / "train_history.json"
    serializable_config = {}
    for k, v in vars(args).items():
        if isinstance(v, Path):
            serializable_config[k] = str(v)
        else:
            serializable_config[k] = v

    save_json(
        history_path,
        {
            "config": serializable_config,
            "history": history,
            "best_auc": best_auc,
            "best_epoch": float(best_epoch),
            "optimal_threshold": optimal_threshold,
            "metrics_at_optimal_threshold": metrics_opt,
        },
    )
    logger.info("Training history saved to %s", history_path)

    try:
        from src.eval.plotting import plot_training_curves

        curves_path = args.output_dir / "training_curves.png"
        plot_training_curves(history, curves_path)
        logger.info("Training curves saved to %s", curves_path)
    except Exception as exc:
        logger.warning("Could not save training curves: %s", exc)


if __name__ == "__main__":
    main()
