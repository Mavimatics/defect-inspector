# Automated Visual Quality Inspection for Manufacturing

A defect-classification pipeline for surface images of precision-manufactured
components — built end-to-end (data pipeline → imbalance-aware training →
honest evaluation → Grad-CAM explainability → web deployment), and trained
entirely from scratch so it doesn't depend on internet-hosted pretrained
weights: a real constraint on air-gapped factory networks, not just a
convenience for reproducibility.

**Live demo:** embedded in my [portfolio site](https://github.com/Mavimatics/AMJonathan) — upload a surface image and get a prediction + Grad-CAM overlay in real time.

## The problem

In precision-manufactured parts — bearings, cast housings, and safety-critical
components like aircraft landing-gear hardware — a surface defect that
escapes visual inspection can propagate into a field failure. Manual visual
inspection doesn't scale with production volume, and it's inconsistent
between inspectors and across a shift. This project asks: how well can a
lightweight CNN, trained on a modest, realistically imbalanced dataset,
flag defects automatically — and can we trust *why* it's flagging them?

## Dataset

[Magnetic Tile Surface Defect dataset](https://github.com/abin24/Magnetic-tile-defect-datasets.)
(Huang et al., *"Surface defect saliency of magnetic tile"*, 2018/2020) — 1,344
grayscale images of magnetic tiles (used in motors/generators) captured on a
real inspection line, labeled into 6 classes, with pixel-level ground-truth
defect masks included for every defective image.

| Class | Count | Share |
|---|---:|---:|
| no_defect | 952 | 70.8% |
| blowhole | 115 | 8.6% |
| uneven | 103 | 7.7% |
| break | 85 | 6.3% |
| crack | 57 | 4.2% |
| fray | 32 | 2.4% |

![Class distribution](artifacts/figures/class_distribution.png)
![Sample gallery](artifacts/figures/sample_gallery.png)

This imbalance is the real story of the project: a classifier that just
predicts "no_defect" every time scores 70.8% accuracy and is useless. Macro-F1
(equal weight per class) is the metric that actually matters here, and it's
what every design decision below optimizes for.

## Pipeline

```
scripts/make_splits.py   → stratified train/val/test manifest (data/manifest.csv)
src/defect_inspector/
  data.py                → Dataset, transforms, imbalance-handling strategies
  models.py               → CompactCNN (98K params) and ResidualCNN (779K params), both from-scratch;
                             optional ResNet18/MobileNetV2 transfer-learning path
  train.py                → CLI training loop, macro-F1 checkpointing, experiment logging
  evaluate.py              → confusion matrix, per-class PR curves, classification report
  gradcam.py               → Grad-CAM + IoU-against-ground-truth-mask validation
  predict.py                → DefectPredictor — the single inference code path used by CLI and the Django demo
tests/                      → 18 pytest tests covering data, models, and inference
deployment/django_snippet/  → views.py, urls.py, and template for the portfolio-site integration
```

Reproduce from scratch:
```bash
git clone https://github.com/abin24/Magnetic-tile-defect-datasets. data
python scripts/make_splits.py --data-dir data --seed 42
python -m defect_inspector.train --model residual_cnn --image-size 64 \
    --epochs 16 --imbalance-strategy weighted_sampler_soft \
    --out artifacts/models/residual_cnn.pt
python -m defect_inspector.evaluate --checkpoint artifacts/models/residual_cnn.pt
python -m defect_inspector.gradcam --checkpoint artifacts/models/residual_cnn.pt
pytest tests/ -v
```

## Handling the imbalance: what actually worked

I logged every training run to `experiments/runs.jsonl` rather than just
keeping the final one — the tuning path is worth showing:

| Strategy | Epochs | Val macro-F1 | Test acc | Test macro-F1 |
|---|---:|---:|---:|---:|
| No correction (baseline) | 10 | 0.138 | 70.4% | 0.138 |
| Full inverse-frequency oversampling | 25 | 0.288 | 37.4% | 0.242 |
| Inverse-frequency weighted loss | 25 | 0.248 | 24.1% | 0.178 |
| **Sqrt-smoothed class-balanced sampling** | 35 (CompactCNN) | 0.395 | 66.0% | 0.317 |
| **Sqrt-smoothed class-balanced sampling** | **16 (ResidualCNN)** | **0.442** | **73.4%** | **0.447** |

Two findings that shaped the final design:

1. **Full inverse-frequency oversampling backfired.** With only 22 training
   images in the smallest class (fray), rebalancing to a uniform 1/6 sampling
   rate meant the model saw the same handful of fray crops ~30× per epoch —
   it memorized specific images instead of generalizing, and training became
   noisy and unstable epoch to epoch. Switching to **sqrt-smoothed**
   class-balanced sampling (weight ∝ 1/count^0.5, from the long-tailed
   recognition literature) still strongly upweights minority classes without
   that collapse.
2. **More capacity didn't automatically help.** CompactCNN (98K params) and
   ResidualCNN (779K params) were both tried; on this data size the deeper
   model only pulled ahead once given enough epochs to actually converge
   (16 epochs at a smaller 64px resolution, vs. CompactCNN's 35 epochs at the
   same resolution) — a useful reminder that "bigger model" and "better model"
   aren't the same claim on a 1.3K-image dataset.

## Results (ResidualCNN, held-out test set, n=203)

![Confusion matrix](artifacts/figures/confusion_matrix.png)

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| no_defect | 0.81 | 0.91 | 0.86 | 143 |
| blowhole | 0.38 | 0.17 | 0.23 | 18 |
| break | 0.29 | 0.31 | 0.30 | 13 |
| crack | 0.38 | 0.38 | 0.38 | 8 |
| fray | 1.00 | 0.20 | 0.33 | 5 |
| uneven | 0.73 | 0.50 | 0.59 | 16 |
| **accuracy** | | | **0.73** | 203 |
| **macro avg** | 0.60 | 0.41 | 0.45 | 203 |

**Honest caveat:** several classes have single-digit test-set support (fray:
n=5, crack: n=8). A single misclassified fray image swings that class's
recall by 20 percentage points. These per-class numbers are directionally
informative, not tight estimates — I'd want at least 3–5× more data per
minority class before quoting a precise recall figure to a stakeholder.
`no_defect` and `uneven` (the two best-supported classes) have numbers I'd
trust with more confidence.

![Precision-recall curves](artifacts/figures/pr_curves.png)

## Explainability: does the model look at the actual defect?

Grad-CAM heatmaps are only useful if they're honest about where the model is
looking — and this dataset happens to ship pixel-level ground-truth defect
masks, so instead of eyeballing whether heatmaps "look plausible," I measured
IoU between the thresholded Grad-CAM heatmap and the true defect mask on every
test-set defect image:

![Grad-CAM gallery](artifacts/figures/gradcam_gallery.png)

| Class | Mean Grad-CAM/mask IoU |
|---|---:|
| uneven | 0.252 |
| fray | 0.092 |
| crack | 0.062 |
| break | 0.020 |
| blowhole | 0.000 |

These IoU scores are low in absolute terms, and I'm reporting that plainly
rather than cherry-picking the best-looking heatmap: at 64px input resolution
and a 3-block residual backbone, the final conv feature map is roughly 8×8,
which produces attention that's directionally correct (broadly over the
tile, not the background) but too coarse to pinpoint small defects
pixel-for-pixel. `uneven` — the spatially largest defect type — localizes
best, which is consistent with that resolution limit rather than contradicting
it. The fix is straightforward and already supported by the code
(`--image-size 128` or `224`, plus a GPU) — it just wasn't available in this
sandbox's single-CPU-core environment; I'd revisit this before pointing the
model at anything higher-stakes than a portfolio demo.

## Testing

```bash
pytest tests/ -v   # 18 tests, data pipeline / model shapes+gradients / inference schema
```

Data and model tests run against a synthetic fixture (not the real 57MB
dataset), so CI doesn't need the dataset checked out. Inference tests are
skipped automatically if no trained checkpoint is present.

## Deployment

Baked directly into the Django portfolio site (`deployment/django_snippet/`),
following the same pattern as the airfoil and audio-denoising projects:
a module-level `DefectPredictor` singleton loaded once per worker process,
a `/defect-inspector/api/predict/` endpoint that accepts an uploaded image
and returns class probabilities plus a base64-encoded Grad-CAM overlay, and a
drop-zone frontend with an "expert details" toggle for the per-class metrics
table. See `deployment/django_snippet/README` inline comments for the
three integration steps (copy the checkpoint, add the package to the
Python path, wire up urls.py).

## What I'd do with more time/compute

- Train at 128–224px on a GPU to sharpen Grad-CAM localization (the current
  IoU numbers point directly at resolution as the bottleneck, not architecture).
- Collect more minority-class examples (fray, crack) before trusting their
  recall numbers for anything beyond a demo.
- Add the ResNet18/MobileNetV2 transfer-learning path (already implemented
  in `models.py`, unused here only because ImageNet weight downloads were
  blocked in the training sandbox) as a proper baseline comparison.
- Swap the JSON-lines experiment log for MLflow if this grows past a handful
  of architectures — the integration point (`ExperimentLogger.log_run`) is
  already isolated to one function.

## Citation

If you use the dataset: Huang, Y., Qiu, C., Wang, X., Wang, S., & Yuan, K.
(2020). *A Compact Convolutional Neural Network for Surface Defect
Inspection.* Sensors, 20(7), 1974.
