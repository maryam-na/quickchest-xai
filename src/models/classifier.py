from __future__ import annotations

import torch
import torch.nn as nn

from src.models.backbone import build_backbone


class PneumoniaClassifier(nn.Module):
    """Binary classifier for pneumonia detection with Grad-CAM-compatible target layer."""

    def __init__(self, backbone_name: str = "resnet50", pretrained: bool = False) -> None:
        super().__init__()
        self.backbone_name = backbone_name.lower()
        if self.backbone_name != "resnet50":
            raise ValueError("Only 'resnet50' is supported.")
        backbone, feature_dim, target_layer = build_backbone(self.backbone_name, pretrained=pretrained)
        backbone.fc = nn.Linear(feature_dim, 1)

        self.model = backbone
        self.target_layer = target_layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model(x)
        if logits.ndim == 2 and logits.shape[1] == 1:
            logits = logits[:, 0]
        return logits

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(x))

    def get_target_layer(self):
        return self.target_layer

    def freeze_backbone(self) -> None:
        for p in self.model.parameters():
            p.requires_grad = False
        for p in self.model.fc.parameters():
            p.requires_grad = True

    def unfreeze_all(self) -> None:
        for p in self.model.parameters():
            p.requires_grad = True
