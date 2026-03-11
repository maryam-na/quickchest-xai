from __future__ import annotations

import torch
import torch.nn.functional as F


class _BaseCAM:
    """Generic CAM extractor for CNN-based classifiers."""

    method_name = "gradcam"

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None

        self._forward_handle = self.target_layer.register_forward_hook(self._save_activation)
        self._backward_handle = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, output) -> None:
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output) -> None:
        self.gradients = grad_output[0].detach()

    def remove_hooks(self) -> None:
        self._forward_handle.remove()
        self._backward_handle.remove()

    def _compute_cam(self, activations: torch.Tensor, gradients: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_index: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            cam: (B, H, W) normalized to [0,1]
            logits: (B,)
            feature_maps: (B, C, h, w)
        """
        self.model.eval()
        logits = self.model(input_tensor)

        if logits.ndim == 1:
            scores = logits
        else:
            if target_index is None:
                target_index = logits.argmax(dim=1)
            scores = logits.gather(1, target_index.view(-1, 1)).squeeze(1)

        self.model.zero_grad(set_to_none=True)
        scores.sum().backward(retain_graph=False)

        if self.activations is None or self.gradients is None:
            raise RuntimeError(f"{self.__class__.__name__} hooks did not capture activations/gradients")

        cam = self._compute_cam(self.activations, self.gradients)

        cam = F.interpolate(
            cam.unsqueeze(1),
            size=input_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)

        cam_min = cam.amin(dim=(1, 2), keepdim=True)
        cam_max = cam.amax(dim=(1, 2), keepdim=True)
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        return cam.detach(), logits.detach(), self.activations.detach()


class GradCAM(_BaseCAM):
    """Standard Grad-CAM."""

    method_name = "gradcam"

    def _compute_cam(self, activations: torch.Tensor, gradients: torch.Tensor) -> torch.Tensor:
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activations).sum(dim=1)
        return F.relu(cam)


class GradCAMPlusPlus(_BaseCAM):
    """Grad-CAM++ with positive-gradient weighting."""

    method_name = "gradcamplusplus"

    def _compute_cam(self, activations: torch.Tensor, gradients: torch.Tensor) -> torch.Tensor:
        eps = 1e-8
        grads_sq = gradients.pow(2)
        grads_cube = grads_sq * gradients
        activation_sum = activations.sum(dim=(2, 3), keepdim=True)

        denom = 2.0 * grads_sq + activation_sum * grads_cube
        denom = torch.where(denom.abs() > eps, denom, torch.full_like(denom, eps))
        alpha = grads_sq / denom
        alpha = torch.where(torch.isfinite(alpha), alpha, torch.zeros_like(alpha))

        positive_grads = F.relu(gradients)
        weights = (alpha * positive_grads).sum(dim=(2, 3), keepdim=True)
        cam = (weights * activations).sum(dim=1)
        return F.relu(cam)


class HiResCAM(_BaseCAM):
    """HiResCAM using elementwise activation-gradient interaction."""

    method_name = "hirescam"

    def _compute_cam(self, activations: torch.Tensor, gradients: torch.Tensor) -> torch.Tensor:
        cam = (activations * gradients).sum(dim=1)
        return F.relu(cam)


CAM_METHODS: dict[str, type[_BaseCAM]] = {
    "gradcam": GradCAM,
    "gradcamplusplus": GradCAMPlusPlus,
    "hirescam": HiResCAM,
}


def create_cam_extractor(
    method: str,
    model: torch.nn.Module,
    target_layer: torch.nn.Module,
) -> _BaseCAM:
    key = method.strip().lower()
    if key not in CAM_METHODS:
        raise ValueError(f"Unsupported CAM method: {method}")
    return CAM_METHODS[key](model=model, target_layer=target_layer)
