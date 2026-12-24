import numpy as np
import torch
import torch.nn as nn
import torchvision

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ResNetFeatureExtractor(nn.Module):
    """Frozen ResNet18; returns concat(layer2, layer3) at stride 8 (384 channels)."""

    def __init__(self, device="cuda"):
        super().__init__()
        net = torchvision.models.resnet18(weights="IMAGENET1K_V1")
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.block2 = net.layer2
        self.block3 = net.layer3
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        for p in self.parameters():
            p.requires_grad_(False)
        self.device = device
        self.to(device).eval()

    @torch.no_grad()
    def forward(self, x):
        x = x.to(self.device)
        x = (x - self.mean) / self.std
        f2 = self.block2(self.stem(x))
        f3 = self.block3(f2)
        f3 = nn.functional.interpolate(
            f3, size=f2.shape[-2:], mode="bilinear", align_corners=False
        )
        return torch.cat([f2, f3], dim=1)


def to_batch(images):
    """List of HWC float32 arrays in [0,1] -> (B,3,H,W) tensor."""
    arr = images if isinstance(images, np.ndarray) else np.stack(images)
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
