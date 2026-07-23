"""
Build a reproducible, stratified train / val / test split manifest for the
Magnetic Tile Surface Defect dataset.

Why a manifest instead of copying files into train/ val/ test/ folders?
- Keeps the original data/ directory untouched (auditable provenance).
- Makes the split 100% reproducible from a single seed.
- Is trivial to version-control (a few KB CSV) instead of duplicating ~57MB
  of images across three folders.

Usage:
    python scripts/make_splits.py --data-dir data --seed 42
"""
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

CLASS_MAP = {
    "MT_Free": "no_defect",
    "MT_Blowhole": "blowhole",
    "MT_Break": "break",
    "MT_Crack": "crack",
    "MT_Fray": "fray",
    "MT_Uneven": "uneven",
}

SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


def collect_images(data_dir: Path):
    by_class = defaultdict(list)
    for folder_name, class_name in CLASS_MAP.items():
        folder = data_dir / folder_name
        if not folder.exists():
            raise FileNotFoundError(f"Expected class folder not found: {folder}")
        images = sorted(folder.rglob("*.jpg"))
        by_class[class_name] = images
    return by_class


def stratified_split(by_class, seed: int):
    rng = random.Random(seed)
    rows = []
    for class_name, images in by_class.items():
        images = images[:]
        rng.shuffle(images)
        n = len(images)
        n_train = int(round(n * SPLIT_RATIOS["train"]))
        n_val = int(round(n * SPLIT_RATIOS["val"]))
        # Guarantee at least 1 sample in val/test even for the smallest class (fray, n=32)
        n_train = min(n_train, n - 2)
        n_val = max(1, n_val)
        splits = (
            ["train"] * n_train
            + ["val"] * n_val
            + ["test"] * (n - n_train - n_val)
        )
        for img_path, split in zip(images, splits):
            mask_path = img_path.with_suffix(".png")
            rows.append(
                {
                    "image_path": str(img_path.as_posix()),
                    "mask_path": str(mask_path.as_posix()) if mask_path.exists() else "",
                    "class_name": class_name,
                    "split": split,
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    by_class = collect_images(args.data_dir)
    rows = stratified_split(by_class, args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "mask_path", "class_name", "split"])
        writer.writeheader()
        writer.writerows(rows)

    # Print a small summary table
    summary = defaultdict(lambda: defaultdict(int))
    for r in rows:
        summary[r["class_name"]][r["split"]] += 1

    print(f"Wrote {len(rows)} rows to {args.out}\n")
    header = f"{'class':<12}{'train':>8}{'val':>8}{'test':>8}{'total':>8}"
    print(header)
    print("-" * len(header))
    for class_name in CLASS_MAP.values():
        s = summary[class_name]
        total = s["train"] + s["val"] + s["test"]
        print(f"{class_name:<12}{s['train']:>8}{s['val']:>8}{s['test']:>8}{total:>8}")


if __name__ == "__main__":
    main()
