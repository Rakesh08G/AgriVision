"""Central configuration for the AgriVision Phase 2 pipeline."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "datasets" / "PlantVillage"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
_mpl_dir = ARTIFACTS_DIR / ".mplconfig"
_mpl_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_dir))
_torch_dir = ARTIFACTS_DIR / ".torch_cache"
_torch_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TORCH_HOME", str(_torch_dir))
CHECKPOINTS_DIR = ARTIFACTS_DIR / "checkpoints"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
SAMPLES_DIR = ARTIFACTS_DIR / "samples"
SPLITS_CSV = ARTIFACTS_DIR / "dataset_splits.csv"

# Selected 4-crop subset (15 classes, 13,237 images) for balanced multi-disease coverage
# within laptop GPU/CPU constraints.
SELECTED_CLASSES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
]

CLASS_DISPLAY_INFO = {
    "Apple___Apple_scab": {"crop": "Apple", "disease": "Apple Scab", "is_healthy": False},
    "Apple___Black_rot": {"crop": "Apple", "disease": "Black Rot", "is_healthy": False},
    "Apple___Cedar_apple_rust": {"crop": "Apple", "disease": "Cedar Apple Rust", "is_healthy": False},
    "Apple___healthy": {"crop": "Apple", "disease": "Healthy", "is_healthy": True},
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "crop": "Corn (Maize)",
        "disease": "Gray Leaf Spot (Cercospora)",
        "is_healthy": False,
    },
    "Corn_(maize)___Common_rust_": {"crop": "Corn (Maize)", "disease": "Common Rust", "is_healthy": False},
    "Corn_(maize)___Northern_Leaf_Blight": {
        "crop": "Corn (Maize)",
        "disease": "Northern Leaf Blight",
        "is_healthy": False,
    },
    "Corn_(maize)___healthy": {"crop": "Corn (Maize)", "disease": "Healthy", "is_healthy": True},
    "Grape___Black_rot": {"crop": "Grape", "disease": "Black Rot", "is_healthy": False},
    "Grape___Esca_(Black_Measles)": {"crop": "Grape", "disease": "Esca (Black Measles)", "is_healthy": False},
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "crop": "Grape",
        "disease": "Leaf Blight (Isariopsis)",
        "is_healthy": False,
    },
    "Grape___healthy": {"crop": "Grape", "disease": "Healthy", "is_healthy": True},
    "Potato___Early_blight": {"crop": "Potato", "disease": "Early Blight", "is_healthy": False},
    "Potato___Late_blight": {"crop": "Potato", "disease": "Late Blight", "is_healthy": False},
    "Potato___healthy": {"crop": "Potato", "disease": "Healthy", "is_healthy": True},
}

IMG_SIZE = 224
SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

BATCH_SIZE = 64
EPOCHS = 5
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
DROPOUT_P = 0.30
MC_DROPOUT_PASSES = 10

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def ensure_artifact_dirs() -> None:
    """Create all artifact subdirectories if they do not exist."""
    for path in (ARTIFACTS_DIR, CHECKPOINTS_DIR, REPORTS_DIR, PLOTS_DIR, SAMPLES_DIR, ARTIFACTS_DIR / ".mplconfig"):
        path.mkdir(parents=True, exist_ok=True)
