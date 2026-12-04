"""Train and compare baseline architectures (MobileNetV2 and ResNet18) on the 4-crop subset."""

import io
import json
import random
import time
from pathlib import Path

from ml.config import (
    BATCH_SIZE,
    CHECKPOINTS_DIR,
    EPOCHS,
    LEARNING_RATE,
    PLOTS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    SEED,
    SELECTED_CLASSES,
    SPLITS_CSV,
    WEIGHT_DECAY,
    ensure_artifact_dirs,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset

from ml.models import build_model, count_parameters
from ml.transforms import get_eval_transforms, get_train_transforms


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PlantVillageSplitDataset(Dataset):
    """Dataset backed by the stratified CSV split manifest."""

    def __init__(self, df: pd.DataFrame, transform=None, preload_bytes: bool = True) -> None:
        self.filepaths = [PROJECT_ROOT / p for p in df["filepath"].tolist()]
        self.labels = df["class_idx"].astype(int).tolist()
        self.transform = transform
        self.raw_bytes: list[bytes] | None = None
        if preload_bytes:
            self.raw_bytes = [p.read_bytes() for p in self.filepaths]

    def __len__(self) -> int:
        return len(self.filepaths)

    def __getitem__(self, idx: int):
        if self.raw_bytes is not None:
            with Image.open(io.BytesIO(self.raw_bytes[idx])) as img:
                rgb = img.convert("RGB")
        else:
            with Image.open(self.filepaths[idx]) as img:
                rgb = img.convert("RGB")
        if self.transform is not None:
            rgb = self.transform(rgb)
        return rgb, self.labels[idx]


def run_epoch(model, loader, criterion, optimizer, scaler, device, is_train: bool):
    """Execute one training or validation epoch."""
    model.train() if is_train else model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    use_amp = device.type == "cuda"

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            if is_train:
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            total_loss += float(loss.item()) * images.size(0)
            preds = logits.argmax(dim=1).detach().cpu().numpy()
            all_preds.extend(preds.tolist())
            all_targets.extend(targets.detach().cpu().numpy().tolist())

    avg_loss = total_loss / max(len(loader.dataset), 1)
    acc = float(np.mean(np.array(all_preds) == np.array(all_targets)))
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro"))
    return avg_loss, acc, macro_f1


def train_architecture(arch: str, train_loader, val_loader, class_weights: torch.Tensor, device: torch.device) -> dict:
    """Train a single backbone architecture and save its best checkpoint."""
    print(f"\n=== Training {arch} on {device} ===")
    model = build_model(arch=arch, num_classes=len(SELECTED_CLASSES), pretrained=True).to(device)
    param_count = count_parameters(model)

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_macro_f1": []}
    best_val_f1 = -1.0
    best_epoch = 0
    ckpt_path = CHECKPOINTS_DIR / f"{arch}_best.pt"
    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        ep_start = time.time()
        tr_loss, tr_acc, _ = run_epoch(model, train_loader, criterion, optimizer, scaler, device, is_train=True)
        val_loss, val_acc, val_f1 = run_epoch(model, val_loader, criterion, optimizer, scaler, device, is_train=False)
        scheduler.step()

        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["train_acc"].append(round(tr_acc, 4))
        history["val_acc"].append(round(val_acc, 4))
        history["val_macro_f1"].append(round(val_f1, 4))

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            torch.save(
                {
                    "arch": arch,
                    "epoch": epoch,
                    "val_acc": val_acc,
                    "val_macro_f1": val_f1,
                    "class_names": SELECTED_CLASSES,
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )

        print(
            f"[{arch}] Epoch {epoch}/{EPOCHS} ({time.time() - ep_start:.1f}s) | "
            f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f}"
        )

    total_time = round(time.time() - start_time, 1)
    return {
        "arch": arch,
        "params": param_count,
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_f1, 4),
        "training_seconds": total_time,
        "checkpoint": str(ckpt_path.relative_to(PROJECT_ROOT)),
        "history": history,
    }


def plot_training_curves(results: dict, plots_dir: Path) -> None:
    """Plot validation accuracy and loss curves comparing all trained models."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = {"mobilenet_v2": "#16a34a", "resnet18": "#2563eb"}

    for arch, data in results.items():
        hist = data["history"]
        epochs = list(range(1, len(hist["val_loss"]) + 1))
        c = colors.get(arch, "#64748b")
        axes[0].plot(epochs, hist["train_loss"], linestyle="--", color=c, alpha=0.6, label=f"{arch} train")
        axes[0].plot(epochs, hist["val_loss"], marker="o", color=c, label=f"{arch} val")
        axes[1].plot(epochs, [x * 100 for x in hist["train_acc"]], linestyle="--", color=c, alpha=0.6, label=f"{arch} train")
        axes[1].plot(epochs, [x * 100 for x in hist["val_acc"]], marker="o", color=c, label=f"{arch} val")

    axes[0].set_title("Cross-Entropy Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Classification Accuracy (%)", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.suptitle("Baseline Model Training Comparison (MobileNetV2 vs ResNet18)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(plots_dir / "training_curves.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ensure_artifact_dirs()
    set_seed(SEED)

    if not SPLITS_CSV.exists():
        raise FileNotFoundError(f"Split manifest not found at {SPLITS_CSV}. Run ml/dataset_eda.py first.")

    df = pd.read_csv(SPLITS_CSV)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    print("Preloading train/val image bytes into memory...")
    t0 = time.time()
    train_ds = PlantVillageSplitDataset(train_df, transform=get_train_transforms(), preload_bytes=True)
    val_ds = PlantVillageSplitDataset(val_df, transform=get_eval_transforms(), preload_bytes=True)
    print(f"Preloaded {len(train_ds) + len(val_ds)} images in {time.time() - t0:.1f}s")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_mem = device.type == "cuda"

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=pin_mem)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=pin_mem)

    # Balanced class weights (dampened via sqrt so minority classes get boosted without destabilizing gradients)
    raw_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(SELECTED_CLASSES)),
        y=train_df["class_idx"].to_numpy(),
    )
    smoothed_weights = np.sqrt(raw_weights)
    class_weights = torch.tensor(smoothed_weights, dtype=torch.float32)

    all_results = {}
    for arch in ("mobilenet_v2", "resnet18"):
        all_results[arch] = train_architecture(arch, train_loader, val_loader, class_weights, device)

    with open(REPORTS_DIR / "training_history.json", "w", encoding="utf-8") as f:
        json.dump({"device": str(device), "models": all_results}, f, indent=2)

    plot_training_curves(all_results, PLOTS_DIR)
    print("\nTraining complete. Reports saved to artifacts/reports/training_history.json")


if __name__ == "__main__":
    main()
