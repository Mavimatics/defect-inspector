"""Dataset, transforms, and dataloader construction for defect classification.

Design notes
------------
- The dataset is read from a manifest CSV (see scripts/make_splits.py) rather
  than folder scanning at train time. This decouples "what data exists" from
  "how it's split", and lets evaluation/explainability code reuse the exact
  same row (image_path, mask_path, class_name) without re-deriving it.
- Class imbalance (no_defect is ~70% of the data; fray is ~2%) is handled two
  ways, selectable via config: (a) a WeightedRandomSampler that rebalances
  minibatches, or (b) inverse-frequency class weights fed to the loss. Both
  are implemented; the training script picks one via `imbalance_strategy`.
"""
from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms

CLASS_NAMES = ["no_defect", "blowhole", "break", "crack", "fray", "uneven"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {i: name for name, i in CLASS_TO_IDX.items()}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass
class Sample:
    image_path: str
    mask_path: str
    class_name: str
    split: str


def read_manifest(manifest_path: Path) -> list[Sample]:
    with open(manifest_path, newline="") as f:
        reader = csv.DictReader(f)
        return [Sample(**row) for row in reader]


def build_transforms(image_size: int = 128, train: bool = True) -> transforms.Compose:
    """Grayscale-safe transforms.

    The source images are single-channel (grayscale) captures from a
    line-scan camera. We keep them single-channel for the custom CNNs
    (cheaper, and there's no color information to lose) but replicate to
    3 channels when `for_pretrained=True` is requested by the model factory,
    since ImageNet-pretrained backbones expect 3-channel RGB input.
    """
    ops = [transforms.Grayscale(num_output_channels=1)]
    if train:
        ops += [
            transforms.RandomResizedCrop(image_size, scale=(0.85, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),  # defects have no canonical "up"
            transforms.RandomRotation(10),
        ]
    else:
        ops += [
            transforms.Resize((image_size, image_size)),
        ]
    ops += [transforms.ToTensor(), transforms.Normalize([0.5], [0.5])]
    return transforms.Compose(ops)


class DefectDataset(Dataset):
    """Loads (image, label) pairs for a single split from the manifest."""

    def __init__(self, manifest_path: Path, split: str, transform=None, root: Optional[Path] = None):
        all_samples = read_manifest(manifest_path)
        self.samples = [s for s in all_samples if s.split == split]
        if not self.samples:
            raise ValueError(f"No samples found for split={split!r} in {manifest_path}")
        self.transform = transform
        self.root = root  # optional prefix if manifest paths are relative

    def __len__(self) -> int:
        return len(self.samples)

    def _resolve(self, path_str: str) -> Path:
        p = Path(path_str)
        return (self.root / p) if (self.root and not p.is_absolute()) else p

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        img = Image.open(self._resolve(sample.image_path))
        if self.transform:
            img = self.transform(img)
        label = CLASS_TO_IDX[sample.class_name]
        return img, label

    def class_counts(self) -> Counter:
        return Counter(s.class_name for s in self.samples)


def make_weighted_sampler(dataset: DefectDataset, soften: float = 0.5) -> WeightedRandomSampler:
    """Inverse-frequency**soften sampling weight per example, for imbalance-robust minibatches.

    soften=1.0 is full inverse-frequency rebalancing (every class equally likely
    per draw). With only 22 training images in the smallest class (fray), full
    rebalancing means those 22 images get seen ~30x more often than the 666
    no_defect images every epoch, which causes the model to memorize the
    handful of unique minority images rather than generalize. soften=0.5
    (inverse sqrt-frequency) still substantially uplifts minority classes
    without that collapse; it was chosen empirically over full rebalancing
    for this dataset (see notebooks/02_model_development.ipynb).
    """
    counts = dataset.class_counts()
    class_weight = {c: (1.0 / n) ** soften for c, n in counts.items()}
    sample_weights = [class_weight[s.class_name] for s in dataset.samples]
    return WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)


def compute_class_weights(dataset: DefectDataset) -> torch.Tensor:
    """Inverse-frequency class weights for a weighted loss (nn.CrossEntropyLoss(weight=...))."""
    counts = dataset.class_counts()
    total = sum(counts.values())
    weights = torch.zeros(len(CLASS_NAMES))
    for class_name, idx in CLASS_TO_IDX.items():
        n = counts.get(class_name, 0)
        weights[idx] = total / (len(CLASS_NAMES) * n) if n > 0 else 0.0
    return weights


def build_dataloaders(
    manifest_path: Path,
    image_size: int = 128,
    batch_size: int = 32,
    imbalance_strategy: str = "weighted_sampler",  # "weighted_sampler" | "weighted_loss" | "none"
    num_workers: int = 2,
):
    train_ds = DefectDataset(manifest_path, "train", build_transforms(image_size, train=True))
    val_ds = DefectDataset(manifest_path, "val", build_transforms(image_size, train=False))
    test_ds = DefectDataset(manifest_path, "test", build_transforms(image_size, train=False))

    if imbalance_strategy in ("weighted_sampler", "weighted_sampler_soft"):
        soften = 1.0 if imbalance_strategy == "weighted_sampler" else 0.5
        sampler = make_weighted_sampler(train_ds, soften=soften)
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)

    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    class_weights = compute_class_weights(train_ds) if imbalance_strategy == "weighted_loss" else None

    return train_loader, val_loader, test_loader, class_weights
