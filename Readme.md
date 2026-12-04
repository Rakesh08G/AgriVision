# AgriVision

AgriVision is a Phase 2 prototype for explainable plant-leaf disease classification. It combines transfer-learning models with confidence estimates, Grad-CAM visual explanations, an approximate leaf-severity estimate, and a React web interface.

The project currently supports **Apple, Corn (Maize), Grape, and Potato** across **15 disease and healthy classes**.

## Features

- Compare MobileNetV2 and ResNet18 image classifiers.
- Return top predictions and MC-Dropout uncertainty information.
- Visualize model attention with Grad-CAM.
- Estimate lesion area using HSV/CIE-LAB color cues and Grad-CAM saliency.
- Display disease-management guidance.
- Run inference through a FastAPI backend and React/Vite frontend.
- Simulate low-light, overexposure, and blur conditions.

> The severity percentage is an approximate Phase 2 baseline, not a validated pixel-level lesion measurement. The system is a research prototype and should not replace professional agricultural diagnosis.

## Results

Evaluation used a stratified held-out test set of 1,986 images from the curated PlantVillage subset.

| Model | Test accuracy | Macro-F1 | ECE | Parameters |
|---|---:|---:|---:|---:|
| MobileNetV2 | 99.45% | 0.9932 | 0.00265 | 2.24M |
| ResNet18 | 99.14% | 0.9896 | 0.00325 | 11.18M |

MobileNetV2 is the selected model based on held-out test performance and model size. Results are from the controlled PlantVillage dataset; real-world field performance may differ.

## Repository Contents

- `backend/` — FastAPI endpoints and combined inference pipeline.
- `frontend/` — React dashboard and Vite configuration.
- `ml/` — dataset preparation, training, evaluation, Grad-CAM, and severity code.
- `artifacts/checkpoints/` — trained MobileNetV2 and ResNet18 weights.
- `tests/` — pipeline and API tests.
- `datasets/download_plantvillage.py` — PlantVillage image downloader.

The full image dataset and generated reports/plots/sample images are not stored in this repository. The model checkpoints are included.

## Run the Application on Windows

### 1. Start the backend

From the project root, create and activate a Python environment, then install the backend and ML dependencies:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install fastapi uvicorn python-multipart torch torchvision numpy Pillow opencv-python matplotlib pandas scikit-learn
```

Start the API:

```powershell
python -m uvicorn backend.main:app --reload
```

The API is available at `http://127.0.0.1:8000`; interactive API documentation is at `http://127.0.0.1:8000/docs`.

### 2. Start the frontend

In a second terminal:

```powershell
Set-Location frontend
npm ci
npm run dev
```

Open the local Vite URL printed in the terminal (normally `http://localhost:5173`). The Vite development server proxies API and artifact requests to the backend on port 8000.

Upload a leaf photo through the diagnostic interface. The trained checkpoints are loaded from `artifacts/checkpoints/`. CUDA is used when available; otherwise inference runs on CPU.

## Dataset and Training

The PlantVillage dataset is not included. To download it, install `huggingface_hub` and run the downloader from the `datasets` directory:

```powershell
python -m pip install huggingface_hub
Set-Location datasets
python download_plantvillage.py
Set-Location ..
```

The downloaded `datasets/PlantVillage/` folder is ignored by Git. Once the dataset is available, run the pipeline from the project root:

```powershell
python -m ml.dataset_eda
python -m ml.train
python -m ml.evaluate
```

Training uses pretrained ImageNet weights and may download them the first time. The pipeline generates local dataset splits, reports, plots, and demo samples; these generated files are intentionally excluded from Git.

## Tests

Install the test dependencies and run the pipeline tests:

```powershell
python -m pip install pytest httpx
python -m pytest tests/test_pipeline.py -q
```

The tests expect the generated dataset reports and sample images, so run dataset preparation, training, and evaluation first if starting from a fresh clone.

## Main API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Service and model status |
| GET | `/api/classes` | Supported disease classes |
| GET | `/api/insights` | Local dataset and evaluation summaries |
| GET | `/api/samples` | Available local demonstration samples |
| POST | `/api/predict` | Predict from an uploaded image |
| POST | `/api/predict-sample` | Predict from a local demonstration sample |

## Limitations and Next Steps

- The current dataset is a curated four-crop subset with controlled backgrounds.
- Grad-CAM is an explanation map, not a ground-truth lesion mask.
- Severity estimation has not been validated against pixel-annotated masks.
- Robustness experiments use synthetic image perturbations.
- Planned work includes annotated-dataset segmentation, field-image validation, weather-based risk analysis, and agricultural question answering.
