"""Quick EDA figures: class distribution (with the imbalance visible) and a
sample gallery of each defect type. Run once to populate artifacts/figures/
for the README and the notebooks.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from defect_inspector.data import CLASS_NAMES, read_manifest

plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white"})


def plot_class_distribution(manifest_path: Path, out_path: Path):
    samples = read_manifest(manifest_path)
    counts = {c: 0 for c in CLASS_NAMES}
    for s in samples:
        counts[s.class_name] += 1

    fig, ax = plt.subplots(figsize=(8, 5))
    names = list(counts.keys())
    values = [counts[n] for n in names]
    colors = ["#1a56db" if n == "no_defect" else "#e05252" for n in names]
    bars = ax.bar(names, values, color=colors)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 10, str(v), ha="center", fontsize=9)
    ax.set_ylabel("Number of images")
    ax.set_title("Class distribution — Magnetic Tile Surface Defect dataset\n(70.8% of images show no defect)")
    plt.xticks(rotation=20)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_sample_gallery(manifest_path: Path, out_path: Path, seed: int = 3):
    samples = read_manifest(manifest_path)
    by_class = {}
    for s in samples:
        by_class.setdefault(s.class_name, []).append(s)

    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(1, len(CLASS_NAMES), figsize=(3 * len(CLASS_NAMES), 3.2))
    for ax, class_name in zip(axes, CLASS_NAMES):
        chosen = by_class[class_name][rng.integers(0, len(by_class[class_name]))]
        img = Image.open(chosen.image_path).convert("L")
        ax.imshow(img, cmap="gray")
        ax.set_title(class_name, fontsize=11)
        ax.axis("off")
    fig.suptitle("One example per class", y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    manifest = Path("data/manifest.csv")
    out_dir = Path("artifacts/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_class_distribution(manifest, out_dir / "class_distribution.png")
    plot_sample_gallery(manifest, out_dir / "sample_gallery.png")
    print(f"Saved EDA figures to {out_dir}/")
