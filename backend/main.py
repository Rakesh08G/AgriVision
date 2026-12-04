"""FastAPI backend serving AgriVision predictions, Grad-CAM visuals, severity, and model insights."""

import io
import json
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from backend.inference import AgriVisionPredictor
from ml.config import (
    ARTIFACTS_DIR,
    CLASS_DISPLAY_INFO,
    PLOTS_DIR,
    REPORTS_DIR,
    SAMPLES_DIR,
    SELECTED_CLASSES,
    ensure_artifact_dirs,
)

predictor: Optional[AgriVisionPredictor] = None


def get_predictor() -> AgriVisionPredictor:
    """Lazy-load or return the singleton predictor."""
    global predictor
    if predictor is None:
        predictor = AgriVisionPredictor()
    return predictor


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_artifact_dirs()
    try:
        get_predictor()
    except Exception:
        # Allow server startup for /api/health & /api/insights even before checkpoints exist
        pass
    yield


app = FastAPI(
    title="AgriVision API",
    description="Explainable AI-Based Multi-Crop Disease Detection, Segmentation & Severity Estimation",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ensure_artifact_dirs()
app.mount("/artifacts", StaticFiles(directory=str(ARTIFACTS_DIR)), name="artifacts")


class SamplePredictRequest(BaseModel):
    filename: str
    arch: str = "best"
    perturbation: str = "clean"


def _read_json_if_exists(path) -> Optional[dict]:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


@app.get("/api/health")
def health_check():
    """Return service status, compute device, and loaded model architectures."""
    pred = get_predictor()
    return {
        "status": "ok",
        "device": str(pred.device),
        "available_models": pred.available_arches(),
        "best_model": pred.best_arch,
        "num_classes": len(SELECTED_CLASSES),
    }


@app.get("/api/classes")
def list_classes():
    """List the 15 supported crop-disease classes."""
    return {
        "num_classes": len(SELECTED_CLASSES),
        "classes": [{"class_name": c, **CLASS_DISPLAY_INFO[c]} for c in SELECTED_CLASSES],
    }


@app.get("/api/samples")
def list_samples():
    """Return representative test-set leaf samples for quick live demonstration."""
    eda = _read_json_if_exists(REPORTS_DIR / "eda_summary.json") or {}
    samples = eda.get("samples", [])
    return {
        "samples": [
            {
                **s,
                "url": f"/artifacts/samples/{s['filename']}",
            }
            for s in samples
            if (SAMPLES_DIR / s["filename"]).exists()
        ]
    }


@app.get("/api/insights")
def get_insights():
    """Return dataset EDA, training curves data, evaluation metrics, and plot URLs."""
    plot_files = {
        "class_distribution": "class_distribution.png",
        "split_distribution": "split_distribution.png",
        "training_curves": "training_curves.png",
        "robustness_comparison": "robustness_comparison.png",
        "confusion_matrix_mobilenet_v2": "confusion_matrix_mobilenet_v2.png",
        "confusion_matrix_resnet18": "confusion_matrix_resnet18.png",
    }
    available_plots = {
        key: f"/artifacts/plots/{filename}" if (PLOTS_DIR / filename).is_file() else None
        for key, filename in plot_files.items()
    }
    return {
        "eda": _read_json_if_exists(REPORTS_DIR / "eda_summary.json"),
        "training": _read_json_if_exists(REPORTS_DIR / "training_history.json"),
        "evaluation": _read_json_if_exists(REPORTS_DIR / "evaluation_summary.json"),
        "plots": available_plots,
    }


@app.post("/api/predict")
async def predict_image(
    file: UploadFile = File(...),
    arch: str = Form("best"),
    perturbation: str = Form("clean"),
):
    """Predict crop disease, uncertainty, Grad-CAM heatmap, and leaf severity for an uploaded image."""
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        pil_img = Image.open(io.BytesIO(contents))
        pil_img.load()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    try:
        return get_predictor().predict(pil_img, arch=arch, perturbation=perturbation)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/predict-sample")
def predict_sample(req: SamplePredictRequest):
    """Run live inference on one of the curated test-set sample images."""
    safe_name = req.filename.replace("..", "").replace("/", "").replace("\\", "")
    sample_path = SAMPLES_DIR / safe_name
    if not sample_path.is_file():
        raise HTTPException(status_code=404, detail=f"Sample image '{safe_name}' not found.")

    with Image.open(sample_path) as img:
        img.load()
        return get_predictor().predict(img, arch=req.arch, perturbation=req.perturbation)
