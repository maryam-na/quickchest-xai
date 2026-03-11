from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch

from src.models.classifier import PneumoniaClassifier


def parse_checkpoint_list(raw_text: str | None) -> list[Path]:
    if raw_text is None:
        return []

    parts = [p.strip() for p in re.split(r"[\n,]+", raw_text) if p.strip()]
    paths: list[Path] = []
    seen: set[Path] = set()
    for part in parts:
        path = Path(part).expanduser().resolve()
        if path not in seen:
            seen.add(path)
            paths.append(path)
    return paths


def load_checkpoint_ensemble(
    checkpoint_paths: list[Path],
    device: torch.device,
) -> tuple[list[PneumoniaClassifier], list[dict[str, Any]], dict[str, Any]]:
    if not checkpoint_paths:
        raise ValueError("checkpoint_paths cannot be empty")

    unique_checkpoint_paths: list[Path] = []
    seen_paths: set[Path] = set()
    for checkpoint_path in checkpoint_paths:
        resolved = checkpoint_path.expanduser().resolve()
        if resolved not in seen_paths:
            seen_paths.add(resolved)
            unique_checkpoint_paths.append(resolved)

    models: list[PneumoniaClassifier] = []
    metadata_list: list[dict[str, Any]] = []
    backbone_name: str | None = None
    image_size: int | None = None
    thresholds: list[float] = []

    for checkpoint_path in unique_checkpoint_paths:
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        metadata = torch.load(checkpoint_path, map_location="cpu")
        current_backbone = str(metadata.get("backbone", "resnet50"))
        current_image_size = int(metadata.get("image_size", 512))
        current_threshold = float(metadata.get("threshold", 0.5))

        if backbone_name is None:
            backbone_name = current_backbone
        elif current_backbone != backbone_name:
            raise ValueError(
                f"All checkpoints in an ensemble must share the same backbone. "
                f"Got {backbone_name} and {current_backbone}."
            )

        if image_size is None:
            image_size = current_image_size
        elif current_image_size != image_size:
            raise ValueError(
                f"All checkpoints in an ensemble must share the same image_size. "
                f"Got {image_size} and {current_image_size}."
            )

        model = PneumoniaClassifier(backbone_name=current_backbone, pretrained=False)
        model.load_state_dict(metadata["model_state_dict"], strict=True)
        model.to(device)
        model.eval()

        models.append(model)
        metadata_list.append(metadata)
        thresholds.append(current_threshold)

    resolved_metadata = {
        "backbone": backbone_name or "resnet50",
        "image_size": int(image_size or 512),
        "threshold": float(sum(thresholds) / max(len(thresholds), 1)),
        "ensemble_size": len(models),
        "checkpoint_paths": [str(p) for p in unique_checkpoint_paths],
    }
    return models, metadata_list, resolved_metadata


@torch.no_grad()
def predict_proba_ensemble(
    models: list[PneumoniaClassifier],
    images: torch.Tensor,
    tta_flip: bool = False,
) -> torch.Tensor:
    if not models:
        raise ValueError("models cannot be empty")

    if images.ndim == 3:
        images = images.unsqueeze(0)

    prob_chunks: list[torch.Tensor] = []
    for model in models:
        logits = model(images)
        prob_chunks.append(torch.sigmoid(logits.float()))

        if tta_flip:
            flipped = torch.flip(images, dims=[-1])
            logits_flip = model(flipped)
            prob_chunks.append(torch.sigmoid(logits_flip.float()))

    return torch.stack(prob_chunks, dim=0).mean(dim=0)
