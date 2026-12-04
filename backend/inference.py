"""Live inference engine combining classification, MC-Dropout uncertainty, Grad-CAM, and severity estimation."""

import base64
import io
import json
from typing import Optional

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter

from backend.guidance_data import DISEASE_GUIDANCE
from ml.config import (
    CHECKPOINTS_DIR,
    CLASS_DISPLAY_INFO,
    IMG_SIZE,
    MC_DROPOUT_PASSES,
    REPORTS_DIR,
    SELECTED_CLASSES,
)
from ml.gradcam import GradCAM, get_target_layer, overlay_gradcam
from ml.models import build_model, predict_with_uncertainty
from ml.segmentation import segment_leaf_and_lesions
from ml.transforms import get_eval_transforms


def _encode_rgb_png_b64(rgb: np.ndarray) -> str:
    """Encode an uint8 RGB array to a base64 PNG data URI."""
    img = Image.fromarray(rgb.astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def apply_demo_perturbation(pil_img: Image.Image, perturbation: str) -> Image.Image:
    """Apply optional lighting/blur simulation for live reliability demonstrations."""
    if perturbation == "low_light":
        return ImageEnhance.Brightness(pil_img).enhance(0.45)
    if perturbation == "overexposed":
        return ImageEnhance.Brightness(pil_img).enhance(1.55)
    if perturbation == "gaussian_blur":
        return pil_img.filter(ImageFilter.GaussianBlur(radius=1.8))
    return pil_img


class AgriVisionPredictor:
    """Loads trained AgriVision checkpoints and runs full explainable diagnostic inference."""

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.transform = get_eval_transforms()
        self.models: dict[str, torch.nn.Module] = {}
        self.class_names: list[str] = list(SELECTED_CLASSES)
        self.best_arch: str = "resnet18"
        self._load_models()

    def _load_models(self) -> None:
        eval_report = REPORTS_DIR / "evaluation_summary.json"
        if eval_report.exists():
            with open(eval_report, "r", encoding="utf-8") as f:
                data = json.load(f)
                self.best_arch = data.get("best_model", self.best_arch)

        for arch in ("mobilenet_v2", "resnet18"):
            ckpt_path = CHECKPOINTS_DIR / f"{arch}_best.pt"
            if ckpt_path.exists():
                ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
                self.class_names = ckpt.get("class_names", self.class_names)
                model = build_model(arch=arch, num_classes=len(self.class_names), pretrained=False)
                model.load_state_dict(ckpt["model_state_dict"])
                model.to(self.device)
                model.eval()
                self.models[arch] = model

        if self.best_arch not in self.models and self.models:
            self.best_arch = next(iter(self.models.keys()))

    def available_arches(self) -> list[str]:
        return list(self.models.keys())

    def predict(
        self,
        pil_image: Image.Image,
        arch: Optional[str] = None,
        perturbation: str = "clean",
    ) -> dict:
        """Run classification, MC Dropout uncertainty, Grad-CAM, and lesion severity estimation."""
        if not self.models:
            raise RuntimeError("No trained model checkpoints found in artifacts/checkpoints/.")

        chosen_arch = self.best_arch if (not arch or arch == "best") else arch
        if chosen_arch not in self.models:
            raise ValueError(f"Requested architecture '{chosen_arch}' is not loaded. Available: {self.available_arches()}")

        model = self.models[chosen_arch]
        rgb_pil = pil_image.convert("RGB")
        perturbed_pil = apply_demo_perturbation(rgb_pil, perturbation)
        display_pil = perturbed_pil.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
        display_rgb = np.array(display_pil, dtype=np.uint8)

        tensor = self.transform(perturbed_pil).unsqueeze(0).to(self.device)

        # 1. MC Dropout classification + uncertainty
        mean_probs, norm_entropy, conf_std, reliability = predict_with_uncertainty(
            model,
            tensor,
            mc_passes=MC_DROPOUT_PASSES,
        )
        pred_idx = int(np.argmax(mean_probs))
        pred_class = self.class_names[pred_idx]
        info = CLASS_DISPLAY_INFO[pred_class]

        top_indices = np.argsort(mean_probs)[::-1][:3]
        top_predictions = [
            {
                "class_name": self.class_names[int(i)],
                "crop": CLASS_DISPLAY_INFO[self.class_names[int(i)]]["crop"],
                "disease": CLASS_DISPLAY_INFO[self.class_names[int(i)]]["disease"],
                "probability": round(float(mean_probs[int(i)]), 4),
            }
            for i in top_indices
        ]

        # 2. Grad-CAM explainability heatmap
        cam_extractor = GradCAM(model, get_target_layer(model, chosen_arch))
        try:
            grad_input = tensor.clone().requires_grad_(True)
            heatmap = cam_extractor.generate(grad_input, class_idx=pred_idx)
        finally:
            cam_extractor.remove_hooks()

        gradcam_rgb = overlay_gradcam(display_rgb, heatmap, alpha=0.45)

        # 3. Diseased-region segmentation & severity estimation
        severity = segment_leaf_and_lesions(
            display_rgb,
            gradcam_heatmap=heatmap,
            is_healthy_pred=info["is_healthy"],
        )

        # 4. Agricultural management guidance
        guidance = DISEASE_GUIDANCE.get(pred_class, {})

        return {
            "model_used": chosen_arch,
            "device": str(self.device),
            "perturbation_applied": perturbation,
            "prediction": {
                "class_name": pred_class,
                "crop": info["crop"],
                "disease": info["disease"],
                "is_healthy": info["is_healthy"],
                "confidence": round(float(mean_probs[pred_idx]), 4),
                "confidence_std": round(conf_std, 4),
                "uncertainty_entropy": round(norm_entropy, 4),
                "reliability_status": reliability,
                "top_3": top_predictions,
            },
            "severity": {
                "leaf_area_px": severity.leaf_area_px,
                "diseased_area_px": severity.diseased_area_px,
                "severity_percent": severity.severity_percent,
                "severity_grade": severity.severity_grade,
                "methodology_note": "HSV/CIE-LAB + Grad-CAM saliency segmentation baseline (Phase 2); U-Net mask benchmark planned for Phase 3.",
            },
            "visuals": {
                "input_image": _encode_rgb_png_b64(display_rgb),
                "gradcam_overlay": _encode_rgb_png_b64(gradcam_rgb),
                "segmentation_overlay": _encode_rgb_png_b64(severity.overlay_rgb),
            },
            "guidance": guidance,
        }
