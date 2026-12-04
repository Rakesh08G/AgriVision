"""Dataset validation, integrity verification, stratified splitting, and EDA plots."""

import json
import shutil
from collections import Counter
from pathlib import Path

from ml.config import (
    CLASS_DISPLAY_INFO,
    DATASET_ROOT,
    PLOTS_DIR,
    REPORTS_DIR,
    SAMPLES_DIR,
    SEED,
    SELECTED_CLASSES,
    SPLITS_CSV,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
    ensure_artifact_dirs,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split


def validate_and_split_dataset() -> dict:
    """Validate selected PlantVillage images, create stratified splits, and export EDA artifacts."""
    ensure_artifact_dirs()
    records = []
    corrupt_files = []
    resolutions = Counter()
    modes = Counter()

    for class_idx, class_name in enumerate(SELECTED_CLASSES):
        class_dir = DATASET_ROOT / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Expected class folder not found: {class_dir}")

        info = CLASS_DISPLAY_INFO[class_name]
        for img_path in sorted(class_dir.iterdir()):
            if not img_path.is_file():
                continue
            try:
                with Image.open(img_path) as im:
                    im.load()
                    resolutions[f"{im.width}x{im.height}"] += 1
                    modes[im.mode] += 1
                records.append({
                    "filepath": str(img_path.relative_to(DATASET_ROOT.parent.parent)),
                    "class_name": class_name,
                    "class_idx": class_idx,
                    "crop": info["crop"],
                    "disease": info["disease"],
                    "is_healthy": info["is_healthy"],
                })
                if len(records) % 3000 == 0:
                    print(f"Validated {len(records)} images...")
            except Exception as exc:
                corrupt_files.append({"path": str(img_path), "error": str(exc)})

    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError("No valid images found for selected classes.")

    # Stratified 70 / 15 / 15 split
    train_df, temp_df = train_test_split(
        df,
        test_size=(VAL_RATIO + TEST_RATIO),
        random_state=SEED,
        stratify=df["class_idx"],
    )
    relative_test = TEST_RATIO / (VAL_RATIO + TEST_RATIO)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test,
        random_state=SEED,
        stratify=temp_df["class_idx"],
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    full_df.to_csv(SPLITS_CSV, index=False)

    # Export clean test-set sample images for the interactive demo UI
    sample_classes = [
        "Apple___Apple_scab",
        "Apple___Cedar_apple_rust",
        "Corn_(maize)___Northern_Leaf_Blight",
        "Corn_(maize)___Common_rust_",
        "Grape___Black_rot",
        "Grape___Esca_(Black_Measles)",
        "Potato___Early_blight",
        "Potato___Late_blight",
        "Apple___healthy",
        "Potato___healthy",
    ]
    sample_manifest = []
    project_root = DATASET_ROOT.parent.parent
    for cls_name in sample_classes:
        subset = test_df[test_df["class_name"] == cls_name]
        if subset.empty:
            continue
        row = subset.iloc[0]
        src = project_root / row["filepath"]
        dst_name = f"{cls_name}.jpg"
        dst = SAMPLES_DIR / dst_name
        shutil.copy2(src, dst)
        sample_manifest.append({
            "filename": dst_name,
            "class_name": cls_name,
            "crop": row["crop"],
            "disease": row["disease"],
        })

    # Summary statistics
    class_counts = (
        full_df.groupby(["class_idx", "class_name", "crop", "disease", "split"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    class_counts["total"] = class_counts["train"] + class_counts["val"] + class_counts["test"]

    crop_totals = full_df.groupby("crop").size().to_dict()
    max_count = int(class_counts["total"].max())
    min_count = int(class_counts["total"].min())

    summary = {
        "total_images": int(len(full_df)),
        "corrupt_images": len(corrupt_files),
        "num_crops": int(full_df["crop"].nunique()),
        "num_classes": int(full_df["class_name"].nunique()),
        "splits": {
            "train": int((full_df["split"] == "train").sum()),
            "val": int((full_df["split"] == "val").sum()),
            "test": int((full_df["split"] == "test").sum()),
        },
        "imbalance_ratio": round(max_count / max(min_count, 1), 2),
        "min_class_count": min_count,
        "max_class_count": max_count,
        "resolutions": dict(resolutions),
        "color_modes": dict(modes),
        "crop_totals": {k: int(v) for k, v in crop_totals.items()},
        "classes": class_counts.to_dict(orient="records"),
        "samples": sample_manifest,
    }

    with open(REPORTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    _generate_eda_plots(class_counts, PLOTS_DIR)
    return summary


def _generate_eda_plots(class_counts: pd.DataFrame, plots_dir: Path) -> None:
    """Create class distribution and split breakdown charts."""
    crop_colors = {
        "Apple": "#ef4444",
        "Corn (Maize)": "#f59e0b",
        "Grape": "#8b5cf6",
        "Potato": "#10b981",
    }

    ordered = class_counts.sort_values(["crop", "total"], ascending=[True, True])
    labels = [f"{r['crop']} — {r['disease']}" for _, r in ordered.iterrows()]
    colors = [crop_colors.get(r["crop"], "#3b82f6") for _, r in ordered.iterrows()]

    fig, ax = plt.subplots(figsize=(11, 7))
    bars = ax.barh(labels, ordered["total"], color=colors, edgecolor="none", height=0.72)
    ax.set_xlabel("Number of Images", fontsize=11, fontweight="bold")
    ax.set_title("AgriVision 4-Crop Subset — Class Distribution (13,237 Images)", fontsize=13, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines[["top", "right"]].set_visible(False)

    for bar in bars:
        width = bar.get_width()
        ax.text(width + 25, bar.get_y() + bar.get_height() / 2, f"{int(width):,}", va="center", fontsize=9)

    ax.set_xlim(0, ordered["total"].max() * 1.15)
    plt.tight_layout()
    plt.savefig(plots_dir / "class_distribution.png", dpi=160)
    plt.close(fig)

    # Stacked train / val / test chart
    fig, ax = plt.subplots(figsize=(11, 7))
    y = np.arange(len(ordered))
    ax.barh(y, ordered["train"], color="#16a34a", label="Train (70%)", height=0.72)
    ax.barh(y, ordered["val"], left=ordered["train"], color="#0ea5e9", label="Validation (15%)", height=0.72)
    ax.barh(
        y,
        ordered["test"],
        left=ordered["train"] + ordered["val"],
        color="#f97316",
        label="Test (15%)",
        height=0.72,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Number of Images", fontsize=11, fontweight="bold")
    ax.set_title("Stratified Train / Validation / Test Split per Class", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(plots_dir / "split_distribution.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    result = validate_and_split_dataset()
    print(
        f"Validated {result['total_images']} images across {result['num_classes']} classes "
        f"({result['num_crops']} crops). Corrupt files: {result['corrupt_images']}."
    )
    print(
        f"Splits -> Train: {result['splits']['train']}, "
        f"Val: {result['splits']['val']}, Test: {result['splits']['test']}"
    )
