"""Model builders and MC-Dropout uncertainty estimation for AgriVision."""

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from torchvision import models

from ml.config import DROPOUT_P, MC_DROPOUT_PASSES


def build_model(arch: str, num_classes: int, pretrained: bool = True, dropout_p: float = DROPOUT_P) -> nn.Module:
    """Instantiate a supported backbone with a dropout-regularized classification head."""
    if arch == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(in_features, num_classes),
        )
        return model

    if arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(in_features, num_classes),
        )
        return model

    raise ValueError(f"Unsupported architecture: {arch}")


def count_parameters(model: nn.Module) -> int:
    """Return total trainable + frozen parameter count."""
    return sum(p.numel() for p in model.parameters())


def enable_mc_dropout(model: nn.Module) -> None:
    """Put only Dropout layers into train mode while keeping BatchNorm in eval mode."""
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()


@torch.no_grad()
def predict_with_uncertainty(
    model: nn.Module,
    input_tensor: torch.Tensor,
    mc_passes: int = MC_DROPOUT_PASSES,
) -> Tuple[np.ndarray, float, float, str]:
    """Run MC Dropout forward passes and return (mean_probs, norm_entropy, std_conf, reliability_label)."""
    num_classes = None
    probs_list = []

    enable_mc_dropout(model)
    for _ in range(mc_passes):
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)
        probs_list.append(probs.squeeze(0).cpu().numpy())
        num_classes = probs.shape[1]

    model.eval()
    stacked = np.stack(probs_list, axis=0)  # (T, C)
    mean_probs = stacked.mean(axis=0)
    pred_idx = int(np.argmax(mean_probs))
    top_conf = float(mean_probs[pred_idx])
    pred_std = float(stacked[:, pred_idx].std())

    eps = 1e-8
    entropy = float(-np.sum(mean_probs * np.log(mean_probs + eps)))
    max_entropy = float(np.log(max(num_classes or len(mean_probs), 2)))
    norm_entropy = float(np.clip(entropy / max_entropy, 0.0, 1.0))

    if top_conf >= 0.85 and norm_entropy <= 0.25 and pred_std <= 0.08:
        reliability = "High Reliability"
    elif top_conf >= 0.60 and norm_entropy <= 0.48:
        reliability = "Moderate Uncertainty"
    else:
        reliability = "Low Reliability — Verify Manually"

    return mean_probs, norm_entropy, pred_std, reliability
