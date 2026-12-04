"""Leaf foreground extraction, diseased-region segmentation, and severity estimation."""

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class SeverityResult:
    """Container for leaf segmentation mask, lesion mask, and severity metrics."""

    leaf_area_px: int
    diseased_area_px: int
    severity_percent: float
    severity_grade: str
    leaf_mask: np.ndarray
    lesion_mask: np.ndarray
    overlay_rgb: np.ndarray


def classify_severity_grade(severity_pct: float, is_healthy_pred: bool) -> str:
    """Map diseased leaf area percentage to an agricultural severity tier."""
    if is_healthy_pred and severity_pct < 2.5:
        return "Healthy"
    if severity_pct < 2.0:
        return "Trace / Minimal"
    if severity_pct < 10.0:
        return "Mild"
    if severity_pct < 25.0:
        return "Moderate"
    return "Severe"


def segment_leaf_and_lesions(
    rgb_image: np.ndarray,
    gradcam_heatmap: Optional[np.ndarray] = None,
    is_healthy_pred: bool = False,
) -> SeverityResult:
    """Segment leaf foreground and visibly diseased tissue via HSV + CIE-LAB thresholding.

    Notes:
        PlantVillage lacks pixel-level ground-truth masks, so this Phase 2 module provides
        an interpretable color-space + morphological lesion estimator (optionally weighted
        near high-saliency Grad-CAM regions). Phase 3 will benchmark against annotated masks.
    """
    h, w = rgb_image.shape[:2]
    hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB)

    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    hue = hsv[:, :, 0]  # OpenCV hue range [0, 179]
    a_chan = lab[:, :, 1].astype(np.float32)  # <128 green, >128 red/brown
    b_chan = lab[:, :, 2].astype(np.float32)  # >128 yellow

    # 1. Foreground leaf mask: exclude neutral bright/dark studio backgrounds.
    # PlantVillage backgrounds are typically low-saturation gray/white/black.
    exg = (
        2.0 * rgb_image[:, :, 1].astype(np.float32)
        - rgb_image[:, :, 0].astype(np.float32)
        - rgb_image[:, :, 2].astype(np.float32)
    )
    leaf_candidate = ((sat > 24) & (val > 25) & (val < 248)) | (exg > 15.0)
    leaf_mask = leaf_candidate.astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # Keep the largest connected leaf component to suppress stray background specks.
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(leaf_mask)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest_idx = 1 + int(np.argmax(areas))
        if areas[largest_idx - 1] > 0.03 * (h * w):
            leaf_mask = np.where(labels == largest_idx, 255, 0).astype(np.uint8)

    leaf_bool = leaf_mask > 0
    leaf_area_px = int(leaf_bool.sum())
    if leaf_area_px < 100:
        # Fallback if leaf segmentation fails on unusual lighting
        leaf_bool = np.ones((h, w), dtype=bool)
        leaf_mask = np.full((h, w), 255, dtype=np.uint8)
        leaf_area_px = h * w

    # 2. Diseased tissue cues inside the leaf:
    # - Chlorosis / yellowing: hue in [15, 34] or elevated b* with reduced greenness
    # - Necrosis / rust / brown-red lesions: hue < 22 or a* >= 122
    # - Powdery / pale white mildew spots: low saturation inside leaf + high value
    healthy_green = (hue >= 34) & (hue <= 88) & (sat >= 35) & (a_chan < 120)
    chlorotic_or_necrotic = (
        (hue < 32)
        | (a_chan >= 121)
        | ((b_chan >= 145) & (a_chan >= 115))
        | ((sat < 45) & (val > 140))
    )
    lesion_bool = leaf_bool & (~healthy_green) & chlorotic_or_necrotic

    if gradcam_heatmap is not None and not is_healthy_pred:
        cam_resized = cv2.resize(gradcam_heatmap, (w, h), interpolation=cv2.INTER_LINEAR)
        # Mildly suppress isolated false-positive edge pixels far from diseased cues
        border_suppress = (cam_resized > 0.12) | (a_chan >= 125) | (hue < 25)
        lesion_bool = lesion_bool & border_suppress

    if is_healthy_pred:
        # Keep only strong indisputable discoloration if predicted healthy
        lesion_bool = leaf_bool & (a_chan >= 132) & (hue < 20)

    lesion_mask = lesion_bool.astype(np.uint8) * 255
    small_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_OPEN, small_kernel, iterations=1)
    lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_CLOSE, small_kernel, iterations=1)

    diseased_area_px = int((lesion_mask > 0).sum())
    severity_pct = round(100.0 * diseased_area_px / max(leaf_area_px, 1), 2)
    severity_grade = classify_severity_grade(severity_pct, is_healthy_pred)

    # 3. Build clean visual overlay: green outline for leaf boundary, crimson highlight for lesions
    overlay = rgb_image.copy()
    leaf_contours, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, leaf_contours, -1, (34, 197, 94), 2)

    lesion_bool_clean = lesion_mask > 0
    if lesion_bool_clean.any():
        red_tint = np.zeros_like(overlay)
        red_tint[:, :] = (239, 68, 68)
        blended = cv2.addWeighted(overlay, 0.55, red_tint, 0.45, 0.0)
        overlay[lesion_bool_clean] = blended[lesion_bool_clean]

    return SeverityResult(
        leaf_area_px=leaf_area_px,
        diseased_area_px=diseased_area_px,
        severity_percent=severity_pct,
        severity_grade=severity_grade,
        leaf_mask=leaf_mask,
        lesion_mask=lesion_mask,
        overlay_rgb=overlay,
    )
