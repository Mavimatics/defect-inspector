import torch

from defect_inspector.models import (
    NUM_CLASSES,
    CompactCNN,
    ResidualCNN,
    build_model,
    count_parameters,
)


def test_compact_cnn_output_shape():
    model = CompactCNN()
    x = torch.randn(4, 1, 64, 64)
    out = model(x)
    assert out.shape == (4, NUM_CLASSES)


def test_residual_cnn_output_shape():
    model = ResidualCNN()
    x = torch.randn(4, 1, 64, 64)
    out = model(x)
    assert out.shape == (4, NUM_CLASSES)


def test_compact_cnn_handles_variable_input_size():
    model = CompactCNN()
    for size in (64, 96, 128):
        x = torch.randn(2, 1, size, size)
        out = model(x)
        assert out.shape == (2, NUM_CLASSES)


def test_build_model_registry():
    for name in ["compact_cnn", "residual_cnn"]:
        model = build_model(name)
        assert count_parameters(model) > 0


def test_build_model_invalid_name_raises():
    import pytest

    with pytest.raises(ValueError):
        build_model("not_a_real_model")


def test_compact_cnn_is_smaller_than_residual_cnn():
    assert count_parameters(CompactCNN()) < count_parameters(ResidualCNN())


def test_model_produces_finite_gradients():
    model = CompactCNN()
    x = torch.randn(4, 1, 64, 64)
    y = torch.tensor([0, 1, 2, 3])
    logits = model(x)
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()
    for p in model.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
