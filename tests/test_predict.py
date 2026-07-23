from pathlib import Path

import pytest
from PIL import Image

from defect_inspector.predict import DefectPredictor

CHECKPOINT = Path(__file__).parent.parent / "artifacts" / "models" / "residual_cnn.pt"


@pytest.mark.skipif(not CHECKPOINT.exists(), reason="Trained checkpoint not present in this environment")
def test_predictor_returns_valid_schema():
    predictor = DefectPredictor(CHECKPOINT)
    img = Image.new("L", (200, 200), color=128)
    result = predictor.predict(img)

    assert result["predicted_class"] in predictor.class_names
    assert set(result["probabilities"].keys()) == set(predictor.class_names)
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-3
    assert isinstance(result["is_defective"], bool)


@pytest.mark.skipif(not CHECKPOINT.exists(), reason="Trained checkpoint not present in this environment")
def test_predictor_is_defective_flag_consistent_with_predicted_class():
    predictor = DefectPredictor(CHECKPOINT)
    img = Image.new("L", (200, 200), color=200)
    result = predictor.predict(img)
    assert result["is_defective"] == (result["predicted_class"] != "no_defect")
