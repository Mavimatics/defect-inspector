"""Add these to the relevant app's urls.py (e.g. projects/urls.py)."""
from django.urls import path

from . import views

urlpatterns = [
    # ... existing project URLs ...
    path("defect-inspector/", views.defect_inspector_view, name="defect_inspector"),
    path("defect-inspector/api/predict/", views.defect_inspector_predict_api, name="defect_inspector_predict_api"),
]
