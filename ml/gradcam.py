"""Grad-CAM explainability implementation for PyTorch CNN backbones."""

from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn


class GradCAM:
    """Compute Gradient-weighted Class Activation Maps for a target conv layer."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module, _inp, output: torch.Tensor) -> None:
        self.activations = output.detach()

    def _save_gradient(self, _module, _grad_inp, grad_out: tuple[torch.Tensor, ...]) -> None:
        self.gradients = grad_out[0].detach()

    def remove_hooks(self) -> None:
        """Detach forward/backward hooks cleanly."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def generate(self, input_tensor: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        """Return a normalized 2D heatmap in [0, 1] matching the input spatial size."""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        score = logits[0, class_idx]
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(
            cam,
            size=input_tensor.shape[2:],
            mode="bilinear",
            align_corners=False,
        )
        heatmap = cam.squeeze().cpu().numpy()
        max_val = float(heatmap.max())
        min_val = float(heatmap.min())
        if max_val - min_val > 1e-8:
            heatmap = (heatmap - min_val) / (max_val - min_val)
        else:
            heatmap = np.zeros_like(heatmap)
        return heatmap.astype(np.float32)


def get_target_layer(model: nn.Module, arch: str) -> nn.Module:
    """Return the final convolutional layer for supported architectures."""
    if arch == "mobilenet_v2":
        return model.features[-1]
    if arch == "resnet18":
        return model.layer4[-1]
    raise ValueError(f"Unsupported architecture for Grad-CAM: {arch}")


def overlay_gradcam(rgb_image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a JET colormap Grad-CAM heatmap onto an uint8 RGB image."""
    h, w = rgb_image.shape[:2]
    resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_CUBIC)
    resized = np.clip(resized, 0.0, 1.0)
    heatmap_uint8 = np.uint8(255 * resized)
    colored_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(rgb_image, 1.0 - alpha, colored_rgb, alpha, 0.0)
    return blended
