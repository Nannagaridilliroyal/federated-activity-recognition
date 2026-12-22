"""Grad-CAM: which image regions pushed the model towards a class."""
from __future__ import annotations

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

from .data import normalise


def grad_cam(model, image: torch.Tensor, device, target: int | None = None):
    """Return (heatmap in [0, 1], class index, probabilities) for one uint8 (3, H, W) image."""
    model.eval()
    x = normalise(image[None].to(device))
    with torch.enable_grad():
        maps = model.features(x).detach().requires_grad_(True)
        logits = model.classifier(maps)
        cls = int(logits.argmax(1)) if target is None else target
        grads = torch.autograd.grad(logits[0, cls], maps)[0]
    cam = F.relu((grads.mean((2, 3), keepdim=True) * maps.detach()).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=image.shape[1:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam / cam.max().clamp(min=1e-8)
    return cam.cpu().numpy(), cls, logits.detach().softmax(1)[0].cpu().numpy()


def overlay(image: torch.Tensor, cam: np.ndarray, strength: float = 0.45) -> np.ndarray:
    """Blend a heatmap over the image."""
    base = image.permute(1, 2, 0).numpy() / 255.0
    heat = matplotlib.colormaps["inferno"](cam)[..., :3]
    return (1 - strength) * base + strength * heat
