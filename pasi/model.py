"""
model.py
========
Multi-architecture PASI regression model.

Supports 7 backbone families via the `--arch` flag:

    resnet18        11M params   CPU-friendly demo/baseline
    resnet50        25M params   Most common in PASI literature
    resnet101       44M params   Higher capacity for large datasets
    efficientnet_b4 19M params   Best accuracy/compute — recommended
    efficientnet_b7 66M params   Maximum accuracy, needs GPU
    vgg16           138M params  Legacy — patch classification only
    vit_b16         86M params   Vision Transformer — needs 1000+ images

U-Net and YOLO are in separate modules:
    pasi/unet.py    — pixel-level lesion segmentation (Area score)
    pasi/yolo.py    — lesion detection wrapper (requires ultralytics)

Architecture overview (all backbones share the same head):

    Input [B, 3, 224, 224]
         │
    Backbone (ImageNet pretrained)
         │  feature_dim  (varies by arch)
    Regression head
    Dropout → Linear(feat→256) → ReLU → BN → Dropout → Linear(256→3) → Sigmoid
         │
    [E_norm, I_norm, D_norm] ∈ (0,1)
         │  × 4, round, clamp
    [E, I, D] ∈ {0,1,2,3,4}
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import (
    ResNet18_Weights, ResNet50_Weights, ResNet101_Weights,
    EfficientNet_B4_Weights, EfficientNet_B7_Weights,
    VGG16_Weights, VGG19_Weights,
    ViT_B_16_Weights,
)


# ─────────────────────────────────────────────────────────────
# Registry of supported architectures
# key  → (constructor_fn, feature_dim, notes)
# ─────────────────────────────────────────────────────────────
ARCH_REGISTRY: Dict[str, Dict] = {
    # ── ResNet family ────────────────────────────────────────
    "resnet18": {
        "params":   "11M",
        "feat_dim": 512,
        "notes":    "CPU-friendly baseline. Good for < 50 images.",
        "min_images": 20,
    },
    "resnet50": {
        "params":   "25M",
        "feat_dim": 2048,
        "notes":    "Most cited backbone in PASI/dermatology literature.",
        "min_images": 100,
    },
    "resnet101": {
        "params":   "44M",
        "feat_dim": 2048,
        "notes":    "Higher capacity. Use with > 500 images.",
        "min_images": 300,
    },
    # ── EfficientNet family ──────────────────────────────────
    "efficientnet_b4": {
        "params":   "19M",
        "feat_dim": 1792,
        "notes":    "Best accuracy/compute ratio. Recommended for PASI scoring.",
        "min_images": 100,
    },
    "efficientnet_b7": {
        "params":   "66M",
        "feat_dim": 2560,
        "notes":    "Highest EfficientNet accuracy. Needs GPU + 500+ images.",
        "min_images": 500,
    },
    # ── VGG family (legacy) ──────────────────────────────────
    "vgg16": {
        "params":   "138M",
        "feat_dim": 4096,
        "notes":    "Legacy. Large memory footprint. Not recommended for new work.",
        "min_images": 200,
    },
    "vgg19": {
        "params":   "143M",
        "feat_dim": 4096,
        "notes":    "Legacy. Marginally deeper than VGG16. Same caveats.",
        "min_images": 200,
    },
    # ── Vision Transformer ───────────────────────────────────
    "vit_b16": {
        "params":   "86M",
        "feat_dim": 768,
        "notes":    "State-of-art but needs 1000+ images to beat EfficientNet.",
        "min_images": 1000,
    },
}


def list_architectures() -> None:
    """Print a formatted table of all supported architectures."""
    print(f"\n{'Arch':<20} {'Params':<8} {'Feat dim':<10} {'Min images':<12} Notes")
    print("-" * 85)
    for name, info in ARCH_REGISTRY.items():
        print(f"  {name:<18} {info['params']:<8} {info['feat_dim']:<10} "
              f"{info['min_images']:<12} {info['notes']}")
    print()


def _build_backbone(arch: str, pretrained: bool) -> Tuple[nn.Module, int]:
    """
    Instantiate the backbone and return (backbone, feature_dim).
    The backbone's original classification head is replaced with nn.Identity().

    Args:
        arch       : Architecture name from ARCH_REGISTRY
        pretrained : Use ImageNet weights

    Returns:
        (backbone_module, output_feature_dimension)
    """
    if arch not in ARCH_REGISTRY:
        raise ValueError(
            f"Unknown architecture '{arch}'.\n"
            f"Supported: {list(ARCH_REGISTRY.keys())}"
        )

    feat_dim = ARCH_REGISTRY[arch]["feat_dim"]

    # ── ResNet family ────────────────────────────────────────────
    if arch == "resnet18":
        w = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.resnet18(weights=w)
        m.fc = nn.Identity()

    elif arch == "resnet50":
        w = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        m = models.resnet50(weights=w)
        m.fc = nn.Identity()

    elif arch == "resnet101":
        w = ResNet101_Weights.IMAGENET1K_V2 if pretrained else None
        m = models.resnet101(weights=w)
        m.fc = nn.Identity()

    # ── EfficientNet family ──────────────────────────────────────
    elif arch == "efficientnet_b4":
        w = EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.efficientnet_b4(weights=w)
        # EfficientNet classifier: Sequential(Dropout, Linear)
        # Replace with Identity to expose the 1792-dim pooled features
        m.classifier = nn.Identity()

    elif arch == "efficientnet_b7":
        w = EfficientNet_B7_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.efficientnet_b7(weights=w)
        m.classifier = nn.Identity()

    # ── VGG family ───────────────────────────────────────────────
    elif arch == "vgg16":
        w = VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.vgg16(weights=w)
        # VGG classifier is a 3-layer MLP; keep first two layers (4096-dim),
        # drop the final 1000-class linear → exposes 4096-dim features
        m.classifier = nn.Sequential(*list(m.classifier.children())[:-1])

    elif arch == "vgg19":
        w = VGG19_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.vgg19(weights=w)
        m.classifier = nn.Sequential(*list(m.classifier.children())[:-1])

    # ── Vision Transformer ───────────────────────────────────────
    elif arch == "vit_b16":
        w = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.vit_b_16(weights=w)
        # ViT head is a single Linear(768→1000); replace with Identity
        m.heads = nn.Identity()

    else:
        raise ValueError(f"Unhandled arch: {arch}")

    return m, feat_dim


# ─────────────────────────────────────────────────────────────
# Main model class
# ─────────────────────────────────────────────────────────────

class PASIModel(nn.Module):
    """
    Multi-architecture PASI regression model.

    Outputs three normalised scores in (0, 1):
        output[0] = erythema     / 4
        output[1] = induration   / 4
        output[2] = desquamation / 4

    Multiply by 4 and round to integer to recover 0–4 PASI scale.

    Args:
        arch            : Backbone name (see ARCH_REGISTRY or list_architectures())
        pretrained      : Load ImageNet weights (strongly recommended)
        freeze_backbone : Freeze backbone — train head only (for tiny datasets)
        dropout_rate    : Dropout in regression head

    Example:
        >>> model = PASIModel(arch="efficientnet_b4")
        >>> x = torch.randn(4, 3, 224, 224)
        >>> model(x).shape
        torch.Size([4, 3])
    """

    def __init__(
        self,
        arch:            str   = "resnet18",
        pretrained:      bool  = True,
        freeze_backbone: bool  = False,
        dropout_rate:    float = 0.4,
    ):
        super().__init__()
        self.arch = arch

        # ── Backbone ─────────────────────────────────────────────
        self.backbone, feat_dim = _build_backbone(arch, pretrained)

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # ── Regression head (identical for all backbones) ─────────
        self.head = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(p=dropout_rate * 0.75),
            nn.Linear(256, 3),
            nn.Sigmoid(),   # output strictly in (0, 1)
        )
        self._init_head()

        info = ARCH_REGISTRY[arch]
        print(
            f"[Model] {arch}  |  {info['params']} params  |  "
            f"feat_dim={feat_dim}  |  {'ImageNet pretrained' if pretrained else 'random init'}"
        )

    def _init_head(self):
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor [B, 3, 224, 224]  — ImageNet-normalised

        Returns:
            Tensor [B, 3]  — (erythema, induration, desquamation) ∈ (0, 1)
        """
        features = self.backbone(x)   # shape depends on arch
        # ViT and some EfficientNet variants return [B, feat] directly;
        # ResNet/VGG also output [B, feat] after our Identity replacement.
        if features.dim() == 4:
            # Safety: if backbone accidentally leaves spatial dims, global-pool them
            features = features.mean(dim=[2, 3])
        return self.head(features)

    def unfreeze_backbone(self, layers: int = 2):
        """
        Progressively unfreeze the last N layer groups of the backbone.

        For ResNet-style backbones, layer groups are layer1…layer4.
        For EfficientNet, unfreezes the last N blocks.
        For ViT, unfreezes the last N transformer encoder blocks.
        For VGG, unfreezes the last N features sub-modules.

        Call after initial head-only training to fine-tune deeper features.

        Args:
            layers: Number of layer groups to unfreeze from the end.
        """
        if self.arch.startswith("resnet"):
            layer_names = ["layer4", "layer3", "layer2", "layer1"]
            to_unfreeze = set(layer_names[:layers])
            for name, param in self.backbone.named_parameters():
                if any(name.startswith(ln) for ln in to_unfreeze):
                    param.requires_grad = True

        elif self.arch.startswith("efficientnet"):
            # EfficientNet has features[0..8] blocks
            all_blocks = list(self.backbone.features.children())
            for block in all_blocks[-layers:]:
                for param in block.parameters():
                    param.requires_grad = True

        elif self.arch == "vit_b16":
            # ViT encoder has 12 blocks (indices 0..11)
            encoder_blocks = list(self.backbone.encoder.layers.children())
            for block in encoder_blocks[-layers:]:
                for param in block.parameters():
                    param.requires_grad = True

        elif self.arch.startswith("vgg"):
            # VGG features are a flat Sequential of Conv/ReLU/Pool layers
            feat_layers = list(self.backbone.features.children())
            for layer in feat_layers[-layers * 4:]:   # approx N conv blocks
                for param in layer.parameters():
                    param.requires_grad = True

    def count_trainable_params(self) -> Dict[str, int]:
        """Return breakdown of trainable vs frozen parameters."""
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in self.parameters())
        return {"trainable": trainable, "frozen": total - trainable, "total": total}


# ─────────────────────────────────────────────────────────────
# Device helper
# ─────────────────────────────────────────────────────────────

def get_device() -> torch.device:
    """
    Auto-detect compute device.
    Priority: CUDA GPU  →  Apple Silicon MPS  →  CPU
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[Device] CUDA GPU: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("[Device] Apple Silicon MPS")
    else:
        device = torch.device("cpu")
        print("[Device] CPU  (training will be slower)")
    return device
