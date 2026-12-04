"""Evaluate trained models on test split, calibration/uncertainty, and lighting/blur robustness."""

import json
from pathlib import Path

from ml.config import (
    BATCH_SIZE,
    CHECKPOINTS_DIR,
    CLASS_DISPLAY_INFO,
    PLOTS_DIR,
    REPORTS_DIR,
    SELECTED_CLASSES,
    SPLITS_CSV,
    ensure_artifact_dirs,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from ml.models import build_model, count_parameters, enable_mc_dropout
from ml.train import PlantVillageSplitDataset
from ml.transforms import get_eval_transforms, get_perturbation_transforms


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict]]:
    """Compute Expected Calibration Error (ECE) and reliability diagram bin statistics."""
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accuracies = (preds == targets).astype(np.float32)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_data = []
    n = len(targets)

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        in_bin = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        count = int(in_bin.sum())
        if count > 0:
            avg_conf = float(confidences[in_bin].mean())
            avg_acc = float(accuracies[in_bin].mean())
            ece += (count / n) * abs(avg_acc - avg_conf)
            bins_data.append({
                "bin": f"{lo:.1f}-{hi:.1f}",
                "count": count,
                "avg_confidence": round(avg_conf, 4),
                "avg_accuracy": round(avg_acc, 4),
            })
        else:
            bins_data.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": 0, "avg_confidence": None, "avg_accuracy": None})

    return round(float(ece), 5), bins_data


@torch.no_grad()
def infer_probs(model: torch.nn.Module, loader: DataLoader, device: torch.device, mc_passes: int = 1):
    """Run deterministic or MC-Dropout inference on a DataLoader."""
    if mc_passes > 1:
        enable_mc_dropout(model)
    else:
        model.eval()

    all_targets = []
    pass_probs = [[] for _ in range(mc_passes)]

    for pass_idx in range(mc_passes):
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            pass_probs[pass_idx].append(probs)
            if pass_idx == 0:
                all_targets.extend(targets.numpy().tolist())

    model.eval()
    stacked = np.stack([np.concatenate(p, axis=0) for p in pass_probs], axis=0)  # (T, N, C)
    mean_probs = stacked.mean(axis=0)
    return mean_probs, np.array(all_targets)


def plot_confusion_matrix(cm: np.ndarray, arch: str, plots_dir: Path) -> None:
    """Save normalized confusion matrix heatmap."""
    short_names = [f"{CLASS_DISPLAY_INFO[c]['crop'][:3]}: {CLASS_DISPLAY_INFO[c]['disease'][:16]}" for c in SELECTED_CLASSES]
    cm_norm = cm.astype(np.float32) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm_norm, cmap="Greens", vmin=0.0, vmax=1.0)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(np.arange(len(short_names)))
    ax.set_yticks(np.arange(len(short_names)))
    ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(short_names, fontsize=8)
    ax.set_xlabel("Predicted Class", fontweight="bold")
    ax.set_ylabel("True Class", fontweight="bold")
    ax.set_title(f"Normalized Test Confusion Matrix — {arch}", fontsize=13, fontweight="bold")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            if val > 0:
                color = "white" if cm_norm[i, j] > 0.55 else "#0f172a"
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=7)

    plt.tight_layout()
    plt.savefig(plots_dir / f"confusion_matrix_{arch}.png", dpi=160)
    plt.close(fig)


def plot_robustness(robustness_results: dict, plots_dir: Path) -> None:
    """Plot clean vs perturbed accuracy across architectures."""
    conditions = list(next(iter(robustness_results.values())).keys())
    x = np.arange(len(conditions))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = {"mobilenet_v2": "#16a34a", "resnet18": "#2563eb"}

    for idx, (arch, cond_map) in enumerate(robustness_results.items()):
        accs = [cond_map[c]["accuracy"] * 100 for c in conditions]
        offset = -width / 2 if idx == 0 else width / 2
        bars = ax.bar(x + offset, accs, width, label=arch, color=colors.get(arch, "#64748b"))
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}%", ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", " ").title() for c in conditions], fontsize=10)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Test Accuracy (%)", fontweight="bold")
    ax.set_title("Generalization Stress-Test Under Lighting & Blur Perturbations", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(plots_dir / "robustness_comparison.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ensure_artifact_dirs()
    df = pd.read_csv(SPLITS_CSV)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    clean_ds = PlantVillageSplitDataset(test_df, transform=get_eval_transforms(), preload_bytes=True)
    clean_loader = DataLoader(clean_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    training_hist_path = REPORTS_DIR / "training_history.json"
    training_hist = {}
    if training_hist_path.exists():
        with open(training_hist_path, "r", encoding="utf-8") as f:
            training_hist = json.load(f).get("models", {})

    model_reports = {}
    robustness_summary = {}

    for arch in ("mobilenet_v2", "resnet18"):
        ckpt_path = CHECKPOINTS_DIR / f"{arch}_best.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint missing: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = build_model(arch=arch, num_classes=len(SELECTED_CLASSES), pretrained=False).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        # MC Dropout evaluation on clean test set (5 passes for dataset-wide calibration)
        probs, targets = infer_probs(model, clean_loader, device, mc_passes=5)
        preds = probs.argmax(axis=1)

        acc = float(accuracy_score(targets, preds))
        macro_f1 = float(f1_score(targets, preds, average="macro"))
        weighted_f1 = float(f1_score(targets, preds, average="weighted"))
        ece, bins = compute_ece(probs, targets)

        # Entropy separation between correct and misclassified samples
        eps = 1e-8
        entropies = -np.sum(probs * np.log(probs + eps), axis=1) / np.log(len(SELECTED_CLASSES))
        correct_mask = preds == targets
        mean_ent_correct = float(entropies[correct_mask].mean()) if correct_mask.any() else 0.0
        mean_ent_wrong = float(entropies[~correct_mask].mean()) if (~correct_mask).any() else 0.0

        cls_rep = classification_report(
            targets,
            preds,
            target_names=SELECTED_CLASSES,
            output_dict=True,
            zero_division=0,
        )
        cm = confusion_matrix(targets, preds)
        plot_confusion_matrix(cm, arch, PLOTS_DIR)

        # Perturbation stress-tests
        pert_transforms = get_perturbation_transforms()
        cond_metrics = {}
        for cond_name, tfm in pert_transforms.items():
            if cond_name == "clean":
                cond_metrics[cond_name] = {"accuracy": round(acc, 4), "macro_f1": round(macro_f1, 4)}
                continue
            p_ds = PlantVillageSplitDataset(test_df, transform=tfm, preload_bytes=False)
            p_ds.raw_bytes = clean_ds.raw_bytes
            p_loader = DataLoader(p_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
            p_probs, p_targets = infer_probs(model, p_loader, device, mc_passes=1)
            p_preds = p_probs.argmax(axis=1)
            cond_metrics[cond_name] = {
                "accuracy": round(float(accuracy_score(p_targets, p_preds)), 4),
                "macro_f1": round(float(f1_score(p_targets, p_preds, average="macro")), 4),
            }
        robustness_summary[arch] = cond_metrics

        model_reports[arch] = {
            "params": count_parameters(model),
            "training_seconds": training_hist.get(arch, {}).get("training_seconds"),
            "best_epoch": ckpt.get("epoch"),
            "test_accuracy": round(acc, 4),
            "test_macro_f1": round(macro_f1, 4),
            "test_weighted_f1": round(weighted_f1, 4),
            "ece": ece,
            "calibration_bins": bins,
            "mean_entropy_correct": round(mean_ent_correct, 4),
            "mean_entropy_incorrect": round(mean_ent_wrong, 4),
            "per_class": {
                k: {
                    "precision": round(v["precision"], 4),
                    "recall": round(v["recall"], 4),
                    "f1": round(v["f1-score"], 4),
                    "support": int(v["support"]),
                }
                for k, v in cls_rep.items()
                if k in SELECTED_CLASSES
            },
            "confusion_matrix": cm.tolist(),
            "robustness": cond_metrics,
        }

        print(
            f"[{arch}] Test Acc: {acc*100:.2f}% | Macro-F1: {macro_f1:.4f} | "
            f"ECE: {ece:.4f} | Entropy(correct/wrong): {mean_ent_correct:.3f}/{mean_ent_wrong:.3f}"
        )

    best_arch = max(model_reports.keys(), key=lambda a: (model_reports[a]["test_macro_f1"], model_reports[a]["test_accuracy"]))
    plot_robustness(robustness_summary, PLOTS_DIR)

    summary = {
        "best_model": best_arch,
        "test_samples": int(len(test_df)),
        "models": model_reports,
        "robustness": robustness_summary,
    }
    with open(REPORTS_DIR / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nEvaluation complete. Best model selected: {best_arch}")


if __name__ == "__main__":
    main()
