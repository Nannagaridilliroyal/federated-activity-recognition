"""The custom CNN and the transfer learning model."""
from __future__ import annotations

import torch
from torch import nn

from .config import NUM_CLASSES


class SmallCNN(nn.Module):
    """Four convolution blocks, global average pooling and a linear classifier.

    GroupNorm replaces BatchNorm because BatchNorm statistics differ between
    clients and are unreliable for the clients that hold very few images.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, widths=(32, 64, 128, 256), dropout=0.3):
        super().__init__()
        blocks, prev = [], 3
        for w in widths:
            blocks += [
                nn.Conv2d(prev, w, 3, padding=1, bias=False), nn.GroupNorm(8, w), nn.ReLU(),
                nn.Conv2d(w, w, 3, padding=1, bias=False), nn.GroupNorm(8, w), nn.ReLU(),
                nn.MaxPool2d(2),
            ]
            prev = w
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(prev, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class ResNet18Transfer(nn.Module):
    """ImageNet ResNet18 with a new classifier, fine-tuned end to end.

    The BatchNorm layers stay frozen at their ImageNet values, for the same
    reason that SmallCNN uses GroupNorm.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, pretrained: bool = True):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features = nn.Sequential(
            net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3, net.layer4
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, num_classes)
        )
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                for p in m.parameters():
                    p.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, x):
        return self.classifier(self.features(x))


MODEL_NAMES = {"cnn": "Custom CNN", "resnet18": "ResNet18 (ImageNet)"}


def build_model(name: str, pretrained: bool = True, seed: int = 0) -> nn.Module:
    """Build a model whose new layers start from a fixed seed."""
    torch.manual_seed(seed)
    if name == "cnn":
        return SmallCNN()
    if name == "resnet18":
        return ResNet18Transfer(pretrained=pretrained)
    raise ValueError(f"Unknown model: {name}")
