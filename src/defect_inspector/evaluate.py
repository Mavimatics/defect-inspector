"""Evaluation: confusion matrix, per-class precision/recall/F1, PR curves,
and a misclassified-examples gallery. Run against the held-out test split.

Usage:
    python -m defect_inspector.evaluate --checkpoint artifacts/models/residual_cnn.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve, average_precision_score

from defect_inspector.data import DefectDataset, build_transforms, CLASS_NAMES
from defect_inspector.models import build_model

plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white"})


def load_checkpoint(path: Path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model_name"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def get_predictions(model, dataset, device="cpu", batch_size=32):
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_probs, all_labels = [], []
    for x, y in loader:
        x = x.to(device)
        probs = F.softmax(model(x), dim=1).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(y.numpy())
    return np.concatenate(all_probs), np.concatenate(all_labels)


def plot_confusion_matrix(y_true, y_pred, class_names, out_path: Path, normalize=True):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    if normalize:
        cm_display = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
        fmt = ".2f"
    else:
        cm_display = cm
        fmt = "d"

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_display, cmap="Blues", vmin=0)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix" + (" (row-normalized)" if normalize else ""))
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val = cm_display[i, j]
            color = "white" if val > cm_display.max() / 2 else "black"
            label = f"{val:{fmt}}" if normalize else f"{int(val)}"
            ax.text(j, i, label, ha="center", va="center", color=color, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return cm


def plot_pr_curves(y_true_onehot, y_probs, class_names, out_path: Path):
    fig, ax = plt.subplots(figsize=(7, 6))
    for i, name in enumerate(class_names):
        precision, recall, _ = precision_recall_curve(y_true_onehot[:, i], y_probs[:, i])
        ap = average_precision_score(y_true_onehot[:, i], y_probs[:, i])
        ax.plot(recall, precision, label=f"{name} (AP={ap:.2f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Per-Class Precision-Recall Curves")
    ax.legend(fontsize=8, loc="lower left")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_evaluation(checkpoint_path: str, manifest_path: str = "data/manifest.csv", out_dir: str = "artifacts/figures"):
    device = "cpu"
    model, ckpt = load_checkpoint(Path(checkpoint_path), device)
    image_size = ckpt["image_size"]

    test_ds = DefectDataset(Path(manifest_path), "test", build_transforms(image_size, train=False))
    probs, labels = get_predictions(model, test_ds, device)
    preds = probs.argmax(1)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = classification_report(labels, preds, target_names=CLASS_NAMES, zero_division=0, output_dict=True)
    print(classification_report(labels, preds, target_names=CLASS_NAMES, zero_division=0))

    cm = plot_confusion_matrix(labels, preds, CLASS_NAMES, out_dir / "confusion_matrix.png")

    onehot = np.eye(len(CLASS_NAMES))[labels]
    plot_pr_curves(onehot, probs, CLASS_NAMES, out_dir / "pr_curves.png")

    with open(out_dir / "classification_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved confusion matrix + PR curves + report to {out_dir}/")
    return report, cm


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="artifacts/models/residual_cnn.pt")
    p.add_argument("--manifest", default="data/manifest.csv")
    p.add_argument("--out-dir", default="artifacts/figures")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_evaluation(args.checkpoint, args.manifest, args.out_dir)
