"""Django view for the live defect-inspection demo on the portfolio site.

Integration notes for the AMJonathan project:
- Drop this file's contents into the relevant app's views.py (e.g. `projects/views.py`),
  or import `predict_defect` from a dedicated `defect_inspector_demo` app.
- Copy `artifacts/models/residual_cnn.pt` into the Django project, e.g.
  `<app>/ml_models/residual_cnn.pt`, and update MODEL_PATH below.
- The model loads once at process start (module-level singleton) — not per
  request — matching how the airfoil project's SHAP explainer is cached.
- Add the defect_inspector package to the Django project's Python path
  (either `pip install -e .` from this repo, or vendor `src/defect_inspector/`
  into the Django app) so `from defect_inspector.predict import DefectPredictor`
  resolves.
"""
import base64
import io
import json
from pathlib import Path

from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST
from PIL import Image

from defect_inspector.gradcam import GradCAM, get_target_layer, make_overlay
from defect_inspector.predict import DefectPredictor

MODEL_PATH = Path(settings.BASE_DIR) / "ml_models" / "residual_cnn.pt"
MAX_UPLOAD_BYTES = 8 * 1024 * 1024  # 8MB

# Loaded once per worker process, not per request.
_predictor: DefectPredictor | None = None
_gradcam: GradCAM | None = None


def get_predictor() -> DefectPredictor:
    global _predictor, _gradcam
    if _predictor is None:
        _predictor = DefectPredictor(MODEL_PATH)
        target_layer = get_target_layer(_predictor.model, _predictor.model_name)
        _gradcam = GradCAM(_predictor.model, target_layer)
    return _predictor


def defect_inspector_view(request):
    """Renders the project detail page with the interactive demo."""
    predictor = get_predictor()
    context = {
        "class_names": predictor.class_names,
        "test_metrics": predictor.test_metrics,
        "model_name": predictor.model_name,
    }
    return render(request, "projects/defect_inspector.html", context)


@csrf_exempt  # replace with a proper CSRF-token fetch from the frontend JS in production
@require_POST
def defect_inspector_predict_api(request):
    """POST an image file (multipart/form-data, field name "image") and get
    back the predicted class, per-class probabilities, and a base64-encoded
    Grad-CAM overlay PNG for display."""
    upload = request.FILES.get("image")
    if upload is None:
        return JsonResponse({"error": "No image uploaded. Expected multipart field 'image'."}, status=400)
    if upload.size > MAX_UPLOAD_BYTES:
        return JsonResponse({"error": "Image too large (max 8MB)."}, status=400)

    try:
        image = Image.open(upload)
        image.verify()
        upload.seek(0)
        image = Image.open(upload)
    except Exception:
        return JsonResponse({"error": "Could not read image file."}, status=400)

    predictor = get_predictor()
    result = predictor.predict(image)

    # Grad-CAM overlay for the predicted class
    import numpy as np
    import torch

    x = predictor.transform(image).unsqueeze(0)
    img_gray = np.array(image.convert("L").resize((predictor.image_size, predictor.image_size)))
    cam, _ = _gradcam(x, class_idx=result["predicted_index"])
    overlay = make_overlay(img_gray, cam)

    buf = io.BytesIO()
    Image.fromarray((overlay * 255).astype("uint8")).save(buf, format="PNG")
    overlay_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    return JsonResponse(
        {
            **result,
            "gradcam_overlay_png_base64": f"data:image/png;base64,{overlay_b64}",
        }
    )
