from __future__ import annotations

from typing import Any

from torchvision import models


def build_backbone(name: str = "resnet50", pretrained: bool = False) -> tuple[Any, int, Any]:
    """Build ResNet50 backbone + feature dimension + target layer for Grad-CAM."""
    name = name.lower()
    if name != "resnet50":
        raise ValueError("Only 'resnet50' is supported in this repository.")

    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    backbone = models.resnet50(weights=weights)
    feature_dim = backbone.fc.in_features
    target_layer = backbone.layer4[-1]
    return backbone, feature_dim, target_layer
