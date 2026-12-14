"""Model builders and freeze/unfreeze helpers for RealWaste."""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models

try:
    import truststore

    truststore.inject_into_ssl()
except Exception:
    pass


SUPPORTED_MODELS: tuple[str, ...] = (
    "baseline_cnn",
    "mobilenet_v3_large",
    "efficientnet_b0",
)


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Conv -> BatchNorm -> ReLU -> MaxPool block."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),
    )


class BaselineCNN(nn.Module):
    """Simple 4-block CNN trained from scratch."""

    def __init__(self, num_classes: int = 9, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(3, 32),
            _conv_block(32, 64),
            _conv_block(64, 128),
            _conv_block(128, 256),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        return self.classifier(x)


def build_model(
    model_name: str,
    num_classes: int = 9,
    pretrained: bool = True,
) -> nn.Module:
    """Create a classifier model by name."""
    if model_name == "baseline_cnn":
        return BaselineCNN(num_classes=num_classes)

    if model_name == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    if model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(
        f"Unsupported model '{model_name}'. Expected one of {SUPPORTED_MODELS}."
    )


def set_backbone_trainable(
    model: nn.Module,
    model_name: str,
    trainable: bool,
) -> None:
    """Freeze or unfreeze backbone layers while keeping the classifier head trainable."""
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model '{model_name}'. Expected one of {SUPPORTED_MODELS}."
        )

    if not hasattr(model, "features") or not hasattr(model, "classifier"):
        raise AttributeError(
            f"Model '{model_name}' must expose '.features' and '.classifier' submodules."
        )

    for param in model.features.parameters():
        param.requires_grad = trainable
    for param in model.classifier.parameters():
        param.requires_grad = True


def apply_stage_train_mode(model: nn.Module, backbone_trainable: bool) -> None:
    """Keep frozen backbone BatchNorm stats fixed during Stage 1."""
    model.train()
    if not backbone_trainable and hasattr(model, "features"):
        model.features.eval()


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Count total, trainable, and frozen parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": int(total),
        "trainable": int(trainable),
        "frozen": int(total - trainable),
    }
