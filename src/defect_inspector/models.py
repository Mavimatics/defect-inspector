"""Model architectures for defect classification.

Two architectures are trained entirely from scratch (no internet access
required at train time) so this pipeline works in air-gapped manufacturing
environments — a real constraint on factory floors, not just a convenience
for this sandbox:

- CompactCNN:   a small 4-block CNN, ~0.3M params. Fast, cheap to deploy.
- ResidualCNN:  a deeper CNN with residual connections, ~1.6M params.
                Used as the "does more capacity help on 1.3K images?" ablation.

A third path, `build_transfer_model`, wraps a torchvision backbone
(ResNet18 / MobileNetV2) with ImageNet weights for teams that *do* have
internet access and want a stronger starting point. It's included for
completeness and is the recommended default once deployed to environments
where pretrained-weight downloads are viable.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_CLASSES = 6


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, pool=True):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_ch)
        self.pool = nn.MaxPool2d(2) if pool else nn.Identity()

    def forward(self, x):
        return self.pool(F.relu(self.bn(self.conv(x))))


class CompactCNN(nn.Module):
    """~0.3M param baseline. Single-channel input, 128x128 expected."""

    def __init__(self, num_classes: int = NUM_CLASSES, in_channels: int = 1, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(in_channels, 16),   # 128 -> 64
            ConvBlock(16, 32),            # 64  -> 32
            ConvBlock(32, 64),            # 32  -> 16
            ConvBlock(64, 128),           # 16  -> 8
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + identity)


class ResidualCNN(nn.Module):
    """~1.6M param deeper ablation with residual blocks at each resolution."""

    def __init__(self, num_classes: int = NUM_CLASSES, in_channels: int = 1, dropout: float = 0.4):
        super().__init__()
        self.stem = ConvBlock(in_channels, 32, pool=True)     # 128 -> 64
        self.stage1 = nn.Sequential(ResidualBlock(32), ConvBlock(32, 64))      # 64 -> 32
        self.stage2 = nn.Sequential(ResidualBlock(64), ConvBlock(64, 128))     # 32 -> 16
        self.stage3 = nn.Sequential(ResidualBlock(128), ConvBlock(128, 256))   # 16 -> 8
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.head(x)


def build_transfer_model(arch: str = "resnet18", num_classes: int = NUM_CLASSES, pretrained: bool = True):
    """3-channel transfer-learning path. Requires internet access to fetch
    ImageNet weights on first use (blocked in some restricted/air-gapped
    environments — see module docstring)."""
    from torchvision import models

    if arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"Unsupported arch: {arch}")
    return model


MODEL_REGISTRY = {
    "compact_cnn": lambda: CompactCNN(),
    "residual_cnn": lambda: ResidualCNN(),
    "resnet18": lambda: build_transfer_model("resnet18"),
    "mobilenet_v2": lambda: build_transfer_model("mobilenet_v2"),
}


def build_model(name: str) -> nn.Module:
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model {name!r}. Options: {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name]()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
