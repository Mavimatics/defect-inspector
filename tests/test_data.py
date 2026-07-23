import csv
from pathlib import Path

import pytest
import torch

from defect_inspector.data import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    DefectDataset,
    build_transforms,
    compute_class_weights,
    make_weighted_sampler,
    read_manifest,
)


@pytest.fixture
def tiny_manifest(tmp_path):
    """A synthetic 6-row manifest backed by tiny generated images, so tests
    don't depend on the real (57MB, gitignored) dataset being present."""
    from PIL import Image

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rows = []
    for i, class_name in enumerate(CLASS_NAMES):
        for split in ["train", "val", "test"]:
            img_path = img_dir / f"{class_name}_{split}.jpg"
            Image.new("L", (50, 50), color=i * 30).save(img_path)
            rows.append({"image_path": str(img_path), "mask_path": "", "class_name": class_name, "split": split})

    manifest_path = tmp_path / "manifest.csv"
    with open(manifest_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "mask_path", "class_name", "split"])
        writer.writeheader()
        writer.writerows(rows)
    return manifest_path


def test_class_mapping_is_consistent():
    assert len(CLASS_NAMES) == 6
    assert set(CLASS_TO_IDX.keys()) == set(CLASS_NAMES)
    assert sorted(CLASS_TO_IDX.values()) == list(range(6))


def test_read_manifest_roundtrip(tiny_manifest):
    samples = read_manifest(tiny_manifest)
    assert len(samples) == 18  # 6 classes * 3 splits
    assert {s.split for s in samples} == {"train", "val", "test"}


def test_dataset_split_filtering(tiny_manifest):
    ds = DefectDataset(tiny_manifest, "train", transform=build_transforms(64, train=False))
    assert len(ds) == 6  # one per class


def test_dataset_missing_split_raises(tiny_manifest):
    with pytest.raises(ValueError):
        DefectDataset(tiny_manifest, "nonexistent_split")


def test_dataset_getitem_shape_and_label_range(tiny_manifest):
    ds = DefectDataset(tiny_manifest, "train", transform=build_transforms(64, train=False))
    img, label = ds[0]
    assert isinstance(img, torch.Tensor)
    assert img.shape == (1, 64, 64)  # single-channel, resized
    assert 0 <= label < len(CLASS_NAMES)


def test_train_transform_output_matches_requested_size(tiny_manifest):
    ds = DefectDataset(tiny_manifest, "train", transform=build_transforms(96, train=True))
    img, _ = ds[0]
    assert img.shape == (1, 96, 96)


def test_class_counts(tiny_manifest):
    ds = DefectDataset(tiny_manifest, "train")
    counts = ds.class_counts()
    assert all(counts[c] == 1 for c in CLASS_NAMES)


def test_weighted_sampler_favors_rare_classes(tiny_manifest):
    # Build an imbalanced tiny dataset by duplicating rows for one class
    samples = read_manifest(tiny_manifest)
    train_rows = [s for s in samples if s.split == "train"]
    ds = DefectDataset(tiny_manifest, "train")
    ds.samples = train_rows + [train_rows[0]] * 9  # 10x "no_defect", 1x everything else
    sampler = make_weighted_sampler(ds, soften=1.0)
    weights = list(sampler.weights)
    # the 10x-duplicated class should have much lower per-sample weight
    assert weights[0] < weights[1]


def test_compute_class_weights_inverse_frequency(tiny_manifest):
    ds = DefectDataset(tiny_manifest, "train")
    weights = compute_class_weights(ds)
    assert weights.shape == (len(CLASS_NAMES),)
    assert torch.allclose(weights, torch.ones(len(CLASS_NAMES)), atol=1e-4)  # perfectly balanced tiny fixture
