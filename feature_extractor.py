"""
feature_extractor.py
--------------------
Extracts intermediate feature maps from a pretrained CNN backbone (ResNet18 or MobileNetV2).
Designed for edge efficiency: lightweight backbone, no heavy augmentation, minimal memory footprint.

Extracted layers (ResNet18):
  - layer1: 64 channels, 1/4 resolution
  - layer2: 128 channels, 1/8 resolution
  - layer3: 256 channels, 1/16 resolution

Features are upsampled to a common spatial size and concatenated.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from typing import Dict, List, Tuple


# ──────────────────────────────────────────────
# Supported backbone configs
# ──────────────────────────────────────────────
BACKBONE_CONFIGS = {
    "resnet18": {
        "layers": ["layer1", "layer2", "layer3"],
        "channels": [64, 128, 256],
    },
    "mobilenet_v2": {
        # features[3], features[6], features[13] give progressively deeper reps
        "layers": ["features.3", "features.6", "features.13"],
        "channels": [24, 32, 96],
    },
}


class FeatureExtractor(nn.Module):
    """
    Hooks into intermediate layers of a pretrained backbone and returns
    concatenated, spatially-aligned feature maps.

    Args:
        backbone_name: 'resnet18' (recommended for edge) or 'mobilenet_v2'
        output_size:   common spatial size (H, W) to resize all feature maps to
        device:        'cpu' or 'cuda'
    """

    def __init__(
        self,
        backbone_name: str = "resnet18",
        output_size: Tuple[int, int] = (56, 56),
        device: str = "cpu",
    ):
        super().__init__()
        assert backbone_name in BACKBONE_CONFIGS, (
            f"Unsupported backbone '{backbone_name}'. "
            f"Choose from {list(BACKBONE_CONFIGS.keys())}"
        )

        self.backbone_name = backbone_name
        self.output_size = output_size
        self.device = device
        self.cfg = BACKBONE_CONFIGS[backbone_name]

        # Load pretrained backbone (inference only – no grad needed for backbone)
        self.backbone = self._load_backbone(backbone_name).to(device)
        self.backbone.eval()
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Register forward hooks
        self._feature_maps: Dict[str, torch.Tensor] = {}
        self._hooks: List = []
        self._register_hooks()

        # Total channel count after concatenation
        self.total_channels: int = sum(self.cfg["channels"])

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    @torch.no_grad()
    def extract(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass. Returns tensor of shape (B, total_channels, H, W)
        where (H, W) = output_size.

        Args:
            x: input image batch (B, 3, H_in, W_in), already normalised.
        """
        self._feature_maps.clear()
        _ = self.backbone(x.to(self.device))

        maps = []
        for layer_name in self.cfg["layers"]:
            feat = self._feature_maps[layer_name]          # (B, C, h, w)
            feat = F.interpolate(
                feat,
                size=self.output_size,
                mode="bilinear",
                align_corners=False,
            )
            maps.append(feat)

        return torch.cat(maps, dim=1)                       # (B, total_channels, H, W)

    @torch.no_grad()
    def extract_per_layer(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Same forward pass, but returns a dict  {layer_name: (B, C, H, W)}
        with each layer's feature map already upsampled to output_size.
        Used by DriftDetector for per-layer monitoring.
        """
        self._feature_maps.clear()
        _ = self.backbone(x.to(self.device))

        result: Dict[str, torch.Tensor] = {}
        for layer_name, n_ch in zip(self.cfg["layers"], self.cfg["channels"]):
            feat = self._feature_maps[layer_name]
            feat = F.interpolate(
                feat,
                size=self.output_size,
                mode="bilinear",
                align_corners=False,
            )
            result[layer_name] = feat
        return result

    # Alias for nn.Module-style calls
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.extract(x)

    def get_total_channels(self) -> int:
        return self.total_channels

    def get_layer_channels(self) -> Dict[str, int]:
        """Returns {layer_name: n_channels} for each hooked layer."""
        return dict(zip(self.cfg["layers"], self.cfg["channels"]))

    # ──────────────────────────────────────────
    # Internals
    # ──────────────────────────────────────────

    def _load_backbone(self, name: str) -> nn.Module:
        if name == "resnet18":
            backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            # Drop classifier head – we only use intermediate maps
            return backbone
        elif name == "mobilenet_v2":
            backbone = models.mobilenet_v2(
                weights=models.MobileNet_V2_Weights.IMAGENET1K_V1
            )
            return backbone

    def _register_hooks(self):
        """Attach forward hooks using layer path strings like 'layer2' or 'features.6'."""

        def _get_module_by_path(model: nn.Module, path: str) -> nn.Module:
            parts = path.split(".")
            m = model
            for p in parts:
                m = getattr(m, p)
            return m

        for layer_name in self.cfg["layers"]:
            module = _get_module_by_path(self.backbone, layer_name)
            # Closure captures layer_name correctly
            handle = module.register_forward_hook(self._make_hook(layer_name))
            self._hooks.append(handle)

    def _make_hook(self, name: str):
        def hook(module, input, output):
            # Store on CPU to save GPU memory during large dataset processing
            self._feature_maps[name] = output.detach()
        return hook

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def __del__(self):
        self.remove_hooks()


# ──────────────────────────────────────────────
# Standard ImageNet preprocessing
# ──────────────────────────────────────────────

def get_transform(img_size: int = 224) -> transforms.Compose:
    """Returns standard ImageNet normalisation transform."""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


# ──────────────────────────────────────────────
# Quick smoke-test
# ──────────────────────────────────────────────

if __name__ == "__main__":
    extractor = FeatureExtractor(backbone_name="resnet18", output_size=(56, 56))
    dummy = torch.randn(1, 3, 224, 224)
    features = extractor.extract(dummy)
    print(f"[FeatureExtractor] Output shape: {features.shape}")
    # Expected: torch.Size([1, 448, 56, 56])  (64+128+256 = 448 channels)
