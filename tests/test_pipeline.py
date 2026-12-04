"""Automated verification tests for AgriVision ML pipeline and FastAPI endpoints."""

from fastapi.testclient import TestClient

from backend.main import app
from ml.config import REPORTS_DIR, SAMPLES_DIR, SELECTED_CLASSES, SPLITS_CSV


def test_dataset_splits_and_reports_exist():
    assert SPLITS_CSV.exists(), "dataset_splits.csv should be generated"
    assert (REPORTS_DIR / "eda_summary.json").exists(), "eda_summary.json should exist"
    assert (REPORTS_DIR / "training_history.json").exists(), "training_history.json should exist"
    assert (REPORTS_DIR / "evaluation_summary.json").exists(), "evaluation_summary.json should exist"


def test_api_health_classes_and_insights():
    with TestClient(app) as client:
        res = client.get("/api/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["num_classes"] == len(SELECTED_CLASSES)
        assert len(body["available_models"]) >= 1

        cls_res = client.get("/api/classes")
        assert cls_res.status_code == 200
        assert cls_res.json()["num_classes"] == 15

        ins_res = client.get("/api/insights")
        assert ins_res.status_code == 200
        ins = ins_res.json()
        assert ins["eda"]["total_images"] == 13237
        assert ins["evaluation"]["best_model"] in ("mobilenet_v2", "resnet18")


def test_api_predict_sample_and_upload():
    samples = list(SAMPLES_DIR.glob("*.jpg"))
    assert samples, "At least one test sample image should exist"
    sample_file = samples[0]

    with TestClient(app) as client:
        res = client.post(
            "/api/predict-sample",
            json={"filename": sample_file.name, "arch": "best", "perturbation": "clean"},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["prediction"]["class_name"] in SELECTED_CLASSES
        assert 0.0 <= data["prediction"]["confidence"] <= 1.0
        assert 0.0 <= data["prediction"]["uncertainty_entropy"] <= 1.0
        assert 0.0 <= data["severity"]["severity_percent"] <= 100.0
        assert data["visuals"]["gradcam_overlay"].startswith("data:image/png;base64,")
        assert data["visuals"]["segmentation_overlay"].startswith("data:image/png;base64,")

        # Also verify multipart file upload endpoint
        with open(sample_file, "rb") as fh:
            up_res = client.post(
                "/api/predict",
                files={"file": (sample_file.name, fh, "image/jpeg")},
                data={"arch": "best", "perturbation": "low_light"},
            )
        assert up_res.status_code == 200
        assert up_res.json()["perturbation_applied"] == "low_light"
