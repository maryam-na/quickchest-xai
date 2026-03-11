from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT_STR = str(PROJECT_ROOT)
if PROJECT_ROOT_STR in sys.path:
    sys.path.remove(PROJECT_ROOT_STR)
sys.path.insert(0, PROJECT_ROOT_STR)

import torch

from src.models.classifier import PneumoniaClassifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export trained checkpoint to TorchScript")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/models/model.ts"))
    parser.add_argument("--image-size", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    backbone = ckpt.get("backbone", "resnet50")
    if backbone != "resnet50":
        raise ValueError(f"Unsupported backbone in checkpoint: {backbone}. This repo supports only resnet50.")
    image_size = int(args.image_size or ckpt.get("image_size", 512))

    model = PneumoniaClassifier(backbone_name=backbone, pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    example = torch.randn(1, 3, image_size, image_size)
    traced = torch.jit.trace(model, example)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    traced.save(str(args.output))
    print(f"TorchScript model exported to {args.output}")


if __name__ == "__main__":
    main()
