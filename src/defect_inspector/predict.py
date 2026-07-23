"""Single-image inference. Powers both the CLI below and the Django
deployment view (deployment/django_snippet/views.py imports DefectPredictor
directly, so there is exactly one inference code path in production).

CLI usage:
    python -m defect_inspector.predict --checkpoint artifacts/models/residual_cnn.pt --image path/to/tile.jpg
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from defect_inspector.data import CLASS_NAMES, build_transforms
from defect_inspector.models import build_model


class DefectPredictor:
    """Loads a checkpoint once; call `.predict(image)` many times.

    Kept deliberately free of file I/O assumptions beyond the checkpoint
    path, so it can be instantiated once as a module-level singleton in a
    web server (see deployment/django_snippet/views.py) instead of
    reloading the model on every request.
    """

    def __init__(self, checkpoint_path: str | Path, device: str = "cpu"):
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        self.model = build_model(ckpt["model_name"])
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.model.to(device)
        self.device = device
        self.image_size = ckpt["image_size"]
        self.class_names = ckpt.get("class_names", CLASS_NAMES)
        self.transform = build_transforms(self.image_size, train=False)
        self.model_name = ckpt["model_name"]
        self.test_metrics = ckpt.get("test_metrics")

    @torch.no_grad()
    def predict(self, image: Image.Image) -> dict:
        x = self.transform(image).unsqueeze(0).to(self.device)
        logits = self.model(x)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().tolist()
        pred_idx = int(torch.tensor(probs).argmax())
        return {
            "predicted_class": self.class_names[pred_idx],
            "predicted_index": pred_idx,
            "probabilities": {name: round(p, 4) for name, p in zip(self.class_names, probs)},
            "is_defective": self.class_names[pred_idx] != "no_defect",
        }


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image", required=True)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    predictor = DefectPredictor(args.checkpoint)
    result = predictor.predict(Image.open(args.image))
    print(json.dumps(result, indent=2))
