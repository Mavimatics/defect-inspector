"""Grad-CAM explainability, plus a mask-overlap sanity check that most
defect-classification portfolios skip: this dataset ships pixel-level
ground-truth defect masks (used originally for segmentation research), so
we can directly measure whether the *classifier's* attention lands on the
actual defect region, rather than on lighting artifacts or tile edges.
That's a much stronger validation than "the heatmap looks plausible."

Usage:
    python -m defect_inspector.gradcam --checkpoint artifacts/models/residual_cnn.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from defect_inspector.data import DefectDataset, build_transforms, CLASS_NAMES, read_manifest
from defect_inspector.evaluate import load_checkpoint


class GradCAM:
    """Minimal Grad-CAM implementation (Selvaraju et al., 2017) — no external
    dependency, so it stays in lockstep with whatever custom architecture
    this project uses (the `pytorch-grad-cam` package assumes common
    torchvision backbones and fights our single-channel custom CNNs)."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None):
        self.model.zero_grad()
        logits = self.model(x)
        if class_idx is None:
            class_idx = logits.argmax(1).item()
        logits[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # global-avg-pool the gradients
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx


def get_target_layer(model, model_name: str):
    if model_name == "compact_cnn":
        return model.features[-1].conv
    elif model_name == "residual_cnn":
        return model.stage3[-1].conv
    else:
        raise ValueError(f"No target layer mapping for {model_name}")


def mask_overlap_score(cam: np.ndarray, mask: np.ndarray, threshold: float = 0.5) -> float:
    """IoU between the thresholded Grad-CAM heatmap and the ground-truth
    defect mask. This is the "does the model actually look at the defect"
    check — a random or edge-fixated heatmap scores near 0."""
    cam_bin = (cam >= threshold).astype(np.uint8)
    mask_bin = (mask > 0).astype(np.uint8)
    intersection = (cam_bin & mask_bin).sum()
    union = (cam_bin | mask_bin).sum()
    return float(intersection / union) if union > 0 else 0.0


def make_overlay(image_gray: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """RGB overlay: grayscale image + a red-hot Grad-CAM heatmap."""
    heatmap = plt.cm.jet(cam)[..., :3]
    base = np.stack([image_gray] * 3, axis=-1) / 255.0
    overlay = 0.55 * base + 0.55 * heatmap
    return np.clip(overlay, 0, 1)


def run_gradcam_gallery(checkpoint_path: str, manifest_path: str = "data/manifest.csv",
                         out_dir: str = "artifacts/figures", n_per_class: int = 2, seed: int = 7):
    model, ckpt = load_checkpoint(Path(checkpoint_path))
    model_name = ckpt["model_name"]
    image_size = ckpt["image_size"]
    target_layer = get_target_layer(model, model_name)
    cam_engine = GradCAM(model, target_layer)

    rng = np.random.default_rng(seed)
    samples = [s for s in read_manifest(Path(manifest_path)) if s.split == "test" and s.mask_path]
    by_class: dict[str, list] = {}
    for s in samples:
        by_class.setdefault(s.class_name, []).append(s)

    transform = build_transforms(image_size, train=False)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    iou_scores = []
    fig_rows = []
    for class_name in CLASS_NAMES:
        chosen = by_class.get(class_name, [])
        if not chosen:
            continue
        idx = rng.choice(len(chosen), size=min(n_per_class, len(chosen)), replace=False)
        for i in idx:
            s = chosen[i]
            img = Image.open(s.image_path)
            img_gray_resized = np.array(img.convert("L").resize((image_size, image_size)))
            x = transform(img).unsqueeze(0)
            x.requires_grad_(False)

            cam, pred_idx = cam_engine(x, class_idx=None)
            overlay = make_overlay(img_gray_resized, cam)

            iou = None
            if class_name != "no_defect" and s.mask_path:
                mask_img = Image.open(s.mask_path).convert("L").resize((image_size, image_size))
                mask_arr = np.array(mask_img)
                iou = mask_overlap_score(cam, mask_arr)
                iou_scores.append((class_name, iou))

            fig_rows.append(
                {
                    "true_class": class_name,
                    "pred_class": CLASS_NAMES[pred_idx],
                    "image": img_gray_resized,
                    "overlay": overlay,
                    "mask": mask_arr if (class_name != "no_defect" and s.mask_path) else None,
                    "iou": iou,
                }
            )

    n = len(fig_rows)
    ncols = 3
    fig, axes = plt.subplots(n, ncols, figsize=(3 * ncols, 3 * n))
    if n == 1:
        axes = axes[None, :]
    for row, data in zip(axes, fig_rows):
        row[0].imshow(data["image"], cmap="gray")
        row[0].set_title(f"true={data['true_class']}", fontsize=9)
        row[1].imshow(data["overlay"])
        correct = "✓" if data["pred_class"] == data["true_class"] else "✗"
        row[1].set_title(f"Grad-CAM (pred={data['pred_class']}) {correct}", fontsize=9)
        if data["mask"] is not None:
            row[2].imshow(data["mask"], cmap="gray")
            row[2].set_title(f"GT mask (IoU={data['iou']:.2f})", fontsize=9)
        else:
            row[2].axis("off")
        for ax in row:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "gradcam_gallery.png", dpi=130)
    plt.close(fig)

    print(f"Saved Grad-CAM gallery to {out_dir / 'gradcam_gallery.png'}")
    if iou_scores:
        mean_iou = np.mean([v for _, v in iou_scores])
        print(f"\nGrad-CAM vs. ground-truth-mask IoU (defect classes only, n={len(iou_scores)}): mean={mean_iou:.3f}")
        by_c: dict[str, list] = {}
        for c, v in iou_scores:
            by_c.setdefault(c, []).append(v)
        for c, vs in by_c.items():
            print(f"  {c:<10} mean IoU={np.mean(vs):.3f}  (n={len(vs)})")
    return iou_scores


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="artifacts/models/residual_cnn.pt")
    p.add_argument("--manifest", default="data/manifest.csv")
    p.add_argument("--out-dir", default="artifacts/figures")
    p.add_argument("--n-per-class", type=int, default=2)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_gradcam_gallery(args.checkpoint, args.manifest, args.out_dir, args.n_per_class)
