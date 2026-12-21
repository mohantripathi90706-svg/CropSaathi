"""MobileNetV3-Large with a custom classification head."""
import torch
from torch import nn
from torchvision import models

from configs.config import WEIGHTS_PATH


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    """MobileNetV3-Large; last layer replaced to output num_classes."""
    weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.mobilenet_v3_large(weights=weights)
    in_features = model.classifier[3].in_features   # 1280
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def load_trained(num_classes: int, path=WEIGHTS_PATH, device: str = "cpu") -> nn.Module:
    """Build the model and load our trained weights (best_model.pth)."""
    model = build_model(num_classes, pretrained=False)
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in ckpt:
                ckpt = ckpt[key]
                break
    model.load_state_dict(ckpt)
    return model.to(device).eval()