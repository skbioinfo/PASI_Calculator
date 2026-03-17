"""
pasi/unet.py
============
U-Net for pixel-level psoriasis lesion segmentation.

Purpose in the PASI pipeline:
    The model.py (ResNet/EfficientNet/ViT) predicts E, I, D scores.
    The PASI formula also needs the AREA score (0–6).
    Clinicians typically estimate area manually.

    U-Net automates this: segment the lesion mask → measure % coverage
    → convert to 0–6 PASI area score.

Pipeline:
    Input image
         │
    U-Net → binary mask (lesion=1, skin=0)
         │
    mask.sum() / total_pixels → lesion_fraction
         │
    fraction_to_pasi_area() → 0–6 PASI area score

Architecture (standard U-Net, Ronneberger et al. 2015):

    Encoder:
        Block1: Conv3×3→64 → Conv3×3→64         [224→224]
        Block2: MaxPool → Conv3×3→128 → 128      [112→112]
        Block3: MaxPool → Conv3×3→256 → 256      [ 56→56 ]
        Block4: MaxPool → Conv3×3→512 → 512      [ 28→28 ]
    Bottleneck:
        MaxPool → Conv3×3→1024 → 1024            [ 14→14 ]
    Decoder:
        Up4: ConvTranspose→512 + skip4 → 512     [ 28→28 ]
        Up3: ConvTranspose→256 + skip3 → 256     [ 56→56 ]
        Up2: ConvTranspose→128 + skip2 → 128     [112→112]
        Up1: ConvTranspose→64  + skip1 → 64      [224→224]
    Head:
        Conv1×1 → 1 → Sigmoid                    binary mask

Training this module requires pixel-level lesion masks
(ground-truth segmentation annotations from a dermatologist).
If you only have image-level E/I/D labels, use PASIModel instead.

Reference:
    Ronneberger O, Fischer P, Brox T.
    U-Net: Convolutional Networks for Biomedical Image Segmentation.
    MICCAI 2015.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ─────────────────────────────────────────────────────────────
# Building blocks
# ─────────────────────────────────────────────────────────────

class ConvBlock(nn.Module):
    """Two consecutive Conv3×3 → BN → ReLU layers (standard U-Net block)."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlock(nn.Module):
    """
    Decoder block: ConvTranspose2d (up-sample) + skip connection + ConvBlock.
    Uses bilinear upsampling instead of transposed convolution if bilinear=True
    (cheaper, fewer artefacts for segmentation).
    """

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, bilinear: bool = True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = ConvBlock(in_ch + skip_ch, out_ch)
        else:
            self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
            self.conv = ConvBlock(in_ch // 2 + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Handle odd spatial dimensions (pad if needed)
        if x.shape != skip.shape:
            x = F.pad(x, [0, skip.shape[3] - x.shape[3],
                          0, skip.shape[2] - x.shape[2]])
        return self.conv(torch.cat([skip, x], dim=1))


# ─────────────────────────────────────────────────────────────
# U-Net
# ─────────────────────────────────────────────────────────────

class PASIUNet(nn.Module):
    """
    U-Net for psoriasis lesion segmentation.

    Input  : [B, 3, H, W]  — RGB skin image (any resolution)
    Output : [B, 1, H, W]  — probability mask, values in (0, 1)
             Threshold at 0.5 to get binary lesion mask.

    Args:
        in_channels  : Input channels (3 for RGB)
        base_filters : Number of filters in first encoder block (default 64)
        bilinear     : Use bilinear upsampling (True) vs transposed conv (False)
        dropout      : Dropout rate in encoder blocks (regularisation)

    Usage:
        >>> model = PASIUNet()
        >>> img   = torch.randn(1, 3, 256, 256)
        >>> mask  = model(img)           # [1, 1, 256, 256], values in (0,1)
        >>> area  = mask_to_pasi_area(mask > 0.5)
    """

    def __init__(
        self,
        in_channels:  int   = 3,
        base_filters: int   = 64,
        bilinear:     bool  = True,
        dropout:      float = 0.1,
    ):
        super().__init__()
        f = base_filters   # shorthand: 64, 128, 256, 512, 1024

        # ── Encoder ──────────────────────────────────────────────
        self.enc1 = ConvBlock(in_channels, f,    dropout=dropout)
        self.enc2 = ConvBlock(f,           f*2,  dropout=dropout)
        self.enc3 = ConvBlock(f*2,         f*4,  dropout=dropout)
        self.enc4 = ConvBlock(f*4,         f*8,  dropout=dropout)
        self.pool = nn.MaxPool2d(2)

        # ── Bottleneck ────────────────────────────────────────────
        self.bottleneck = ConvBlock(f*8, f*16, dropout=dropout)

        # ── Decoder ──────────────────────────────────────────────
        self.dec4 = UpBlock(f*16, f*8,  f*8,  bilinear)
        self.dec3 = UpBlock(f*8,  f*4,  f*4,  bilinear)
        self.dec2 = UpBlock(f*4,  f*2,  f*2,  bilinear)
        self.dec1 = UpBlock(f*2,  f,    f,    bilinear)

        # ── Output head ───────────────────────────────────────────
        self.head = nn.Sequential(
            nn.Conv2d(f, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder (save skip connections)
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(self.pool(s2))
        s4 = self.enc4(self.pool(s3))

        # Bottleneck
        b  = self.bottleneck(self.pool(s4))

        # Decoder (with skip connections)
        x = self.dec4(b,  s4)
        x = self.dec3(x,  s3)
        x = self.dec2(x,  s2)
        x = self.dec1(x,  s1)

        return self.head(x)   # [B, 1, H, W]

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ─────────────────────────────────────────────────────────────
# Area score conversion
# ─────────────────────────────────────────────────────────────

# PASI area score thresholds (Fredriksson & Pettersson, 1978)
_AREA_THRESHOLDS = [
    (0.00, 0),   # 0%
    (0.10, 1),   # < 10%
    (0.30, 2),   # 10–30%
    (0.50, 3),   # 30–50%
    (0.70, 4),   # 50–70%
    (0.90, 5),   # 70–90%
    (1.01, 6),   # > 90%
]


def fraction_to_pasi_area(fraction: float) -> int:
    """
    Convert lesion area fraction (0.0–1.0) to PASI area score (0–6).

    Args:
        fraction : Lesion pixels / total pixels, range [0, 1]

    Returns:
        PASI area score 0–6

    Example:
        >>> fraction_to_pasi_area(0.25)
        2
        >>> fraction_to_pasi_area(0.75)
        5
    """
    for threshold, score in _AREA_THRESHOLDS:
        if fraction <= threshold:
            return score
    return 6


@torch.no_grad()
def mask_to_pasi_area(
    mask:       torch.Tensor,   # [B, 1, H, W] or [1, H, W] — binary
    threshold:  float = 0.5,
) -> list:
    """
    Convert U-Net probability masks to PASI area scores.

    Args:
        mask      : Model output probability map [B, 1, H, W] or [1, H, W]
        threshold : Binarisation threshold (default 0.5)

    Returns:
        List of PASI area scores (one per batch item)

    Example:
        >>> unet  = PASIUNet()
        >>> prob  = unet(image_tensor)
        >>> areas = mask_to_pasi_area(prob)
        >>> print(areas)   # e.g. [2, 3, 1]
    """
    if mask.dim() == 3:
        mask = mask.unsqueeze(0)

    binary    = (mask > threshold).float()
    B, _, H, W = binary.shape
    total_px  = H * W

    scores = []
    for b in range(B):
        lesion_px = float(binary[b].sum())
        fraction  = lesion_px / total_px
        scores.append(fraction_to_pasi_area(fraction))
    return scores


# ─────────────────────────────────────────────────────────────
# U-Net training loss
# ─────────────────────────────────────────────────────────────

class DiceBCELoss(nn.Module):
    """
    Combined Dice + BCE loss for segmentation.

    Dice loss handles class imbalance (lesion << background).
    BCE loss provides stable gradient for empty masks (score=0 cases).

    Args:
        dice_weight : Weight for Dice component (0.0 = pure BCE)
        smooth      : Smoothing to avoid division by zero
    """

    def __init__(self, dice_weight: float = 0.5, smooth: float = 1e-6):
        super().__init__()
        self.dice_weight = dice_weight
        self.smooth      = smooth
        self.bce         = nn.BCELoss()

    def dice_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_flat   = pred.view(-1)
        target_flat = target.view(-1)
        intersection = (pred_flat * target_flat).sum()
        return 1 - (2. * intersection + self.smooth) / \
               (pred_flat.sum() + target_flat.sum() + self.smooth)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce  = self.bce(pred, target)
        dice = self.dice_loss(pred, target)
        return (1 - self.dice_weight) * bce + self.dice_weight * dice


# ─────────────────────────────────────────────────────────────
# Segmentation metrics
# ─────────────────────────────────────────────────────────────

def iou_score(pred_mask: torch.Tensor, true_mask: torch.Tensor, threshold: float = 0.5) -> float:
    """
    Intersection-over-Union (Jaccard index) for binary segmentation.
    Standard evaluation metric for U-Net lesion segmentation.

    Args:
        pred_mask : [B, 1, H, W] probability map
        true_mask : [B, 1, H, W] ground truth binary mask
        threshold : Binarisation threshold

    Returns:
        Mean IoU across the batch
    """
    pred_bin = (pred_mask > threshold).float()
    true_bin = true_mask.float()

    intersection = (pred_bin * true_bin).sum(dim=[1, 2, 3])
    union        = (pred_bin + true_bin).clamp(0, 1).sum(dim=[1, 2, 3])
    iou          = (intersection + 1e-6) / (union + 1e-6)
    return float(iou.mean())


def dice_score(pred_mask: torch.Tensor, true_mask: torch.Tensor, threshold: float = 0.5) -> float:
    """
    Dice coefficient (F1 score) for segmentation evaluation.
    Commonly reported alongside IoU in dermatology segmentation papers.
    """
    pred_bin = (pred_mask > threshold).float()
    true_bin = true_mask.float()

    intersection = (pred_bin * true_bin).sum(dim=[1, 2, 3])
    dice = (2 * intersection + 1e-6) / (pred_bin.sum(dim=[1, 2, 3]) + true_bin.sum(dim=[1, 2, 3]) + 1e-6)
    return float(dice.mean())
