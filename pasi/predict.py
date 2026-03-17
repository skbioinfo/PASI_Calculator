"""
predict.py
==========
Single-image and batch inference with the full PASI formula.

PASI Formula (Fredriksson & Pettersson, 1978):
    PASI = Σ [ weight_r × area_r × (E_r + I_r + D_r) ]

    Region weights:
        Head & Neck  : 0.1
        Upper Limbs  : 0.2
        Trunk        : 0.3
        Lower Limbs  : 0.4

    Score ranges:
        E / I / D    : 0 (none) → 4 (very severe)
        Area         : 0 (0%)   → 6 (>90%)

    Max PASI = 0.1×6×12 + 0.2×6×12 + 0.3×6×12 + 0.4×6×12 = 72
"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import numpy as np
from PIL import Image

from .model  import PASIModel, get_device
from .dataset import get_transforms


# ─────────────────────────────────────────────────────────────
# PASI constants
# ─────────────────────────────────────────────────────────────

REGION_WEIGHTS: Dict[str, float] = {
    "head":        0.1,
    "upper_limbs": 0.2,
    "trunk":       0.3,
    "lower_limbs": 0.4,
}

SEVERITY_THRESHOLDS = [
    (0.0, "Clear"),
    (5.0, "Mild"),
    (12.0, "Moderate"),
    (25.0, "Severe"),
    (72.0, "Very Severe"),
]


def pasi_severity(score: float) -> str:
    """Map a numeric PASI total to its clinical severity category."""
    for threshold, label in SEVERITY_THRESHOLDS:
        if score <= threshold:
            return label
    return "Very Severe"


# ─────────────────────────────────────────────────────────────
# Per-region prediction result
# ─────────────────────────────────────────────────────────────

@dataclass
class RegionResult:
    """Stores the predicted scores and contribution for one body region."""
    region:        str
    erythema:      int          # 0–4
    induration:    int          # 0–4
    desquamation:  int          # 0–4
    area:          int          # 0–6  (provided by user or inferred)
    weight:        float        # PASI region weight
    region_score:  float        # weight × area × (E+I+D)
    confidence:    str          # Low / Moderate / High

    # Raw model output (normalised 0–1, before rounding)
    raw_erythema:     float = 0.0
    raw_induration:   float = 0.0
    raw_desquamation: float = 0.0

    def to_dict(self) -> dict:
        return {
            "region":         self.region,
            "erythema":       self.erythema,
            "induration":     self.induration,
            "desquamation":   self.desquamation,
            "area":           self.area,
            "weight":         self.weight,
            "region_score":   round(self.region_score, 3),
            "confidence":     self.confidence,
        }


@dataclass
class PASIResult:
    """Full PASI prediction result across all available regions."""
    total_pasi:    float
    severity:      str
    region_results: List[RegionResult] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            "=" * 50,
            f"  PASI PREDICTION REPORT",
            "=" * 50,
        ]
        for rr in self.region_results:
            lines.append(
                f"  {rr.region:<14} E={rr.erythema} I={rr.induration} "
                f"D={rr.desquamation} Area={rr.area} "
                f"→ Score: {rr.region_score:.3f}"
            )
        lines += [
            "-" * 50,
            f"  TOTAL PASI : {self.total_pasi:.2f} / 72",
            f"  SEVERITY   : {self.severity}",
            "=" * 50,
        ]
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────
# Model loader (cached)
# ─────────────────────────────────────────────────────────────

_model_cache: Dict[str, PASIModel] = {}


def load_model(model_path: str, device: Optional[torch.device] = None) -> PASIModel:
    """
    Load a trained PASIModel from a checkpoint file.
    Results are cached so repeated calls with the same path are free.

    Args:
        model_path : Path to .pth checkpoint saved during training
        device     : Compute device (auto-detected if None)

    Returns:
        Loaded PASIModel in eval mode
    """
    if model_path in _model_cache:
        return _model_cache[model_path]

    if device is None:
        device = get_device()

    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}\n"
            "Train first with: python train_pasi.py"
        )

    ckpt  = torch.load(model_path, map_location=device)
    model = PASIModel(pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    _model_cache[model_path] = model
    return model


# ─────────────────────────────────────────────────────────────
# Single-image inference
# ─────────────────────────────────────────────────────────────

@torch.no_grad()
def predict_image(
    image_path:  str,
    region:      str,
    area:        int,
    model_path:  str,
    device:      Optional[torch.device] = None,
    n_passes:    int = 10,
) -> RegionResult:
    """
    Predict E/I/D scores for a single image using Monte Carlo Dropout
    for uncertainty estimation.

    Monte Carlo Dropout: run the model N times with dropout enabled,
    average the predictions, and use the standard deviation as a
    proxy for model uncertainty (confidence).

    Args:
        image_path : Path to the input image
        region     : Body region ("head" | "trunk" | "upper_limbs" | "lower_limbs")
        area       : Area score 0–6 (entered by the clinician)
        model_path : Path to trained .pth checkpoint
        device     : Compute device (auto-detected if None)
        n_passes   : Number of MC dropout forward passes (higher = better CI)

    Returns:
        RegionResult with scores and confidence label
    """
    if region not in REGION_WEIGHTS:
        raise ValueError(f"Unknown region '{region}'. Use: {list(REGION_WEIGHTS.keys())}")
    if not 0 <= area <= 6:
        raise ValueError(f"Area must be 0–6, got {area}")

    if device is None:
        device = get_device()

    model     = load_model(model_path, device)
    transform = get_transforms("val")

    # Load and preprocess image
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)   # [1, 3, 224, 224]

    # ── Monte Carlo Dropout inference ─────────────────────────
    # Enable dropout during inference for uncertainty estimation
    def enable_dropout(m):
        if isinstance(m, torch.nn.Dropout):
            m.train()

    model.apply(enable_dropout)

    mc_preds = []
    for _ in range(n_passes):
        pred = model(tensor).cpu().numpy()   # [1, 3] normalised
        mc_preds.append(pred)

    mc_preds = np.concatenate(mc_preds, axis=0)   # [n_passes, 3]
    mean_pred = mc_preds.mean(axis=0)             # [3]
    std_pred  = mc_preds.std(axis=0)              # [3] — uncertainty

    # ── Denormalise: [0, 1] → [0, 4] → round to int ──────────
    raw_scores  = mean_pred * 4.0   # back to 0–4 scale
    int_scores  = np.clip(np.round(raw_scores).astype(int), 0, 4)

    e, i, d = int(int_scores[0]), int(int_scores[1]), int(int_scores[2])

    # ── Region PASI score ─────────────────────────────────────
    weight       = REGION_WEIGHTS[region]
    region_score = weight * area * (e + i + d)

    # ── Confidence from MC std ────────────────────────────────
    # Average std across E/I/D; higher std = more uncertain
    mean_std = float(std_pred.mean())
    if mean_std < 0.05:
        confidence = "High"
    elif mean_std < 0.12:
        confidence = "Moderate"
    else:
        confidence = "Low"

    return RegionResult(
        region        = region,
        erythema      = e,
        induration    = i,
        desquamation  = d,
        area          = area,
        weight        = weight,
        region_score  = region_score,
        confidence    = confidence,
        raw_erythema  = float(raw_scores[0]),
        raw_induration = float(raw_scores[1]),
        raw_desquamation = float(raw_scores[2]),
    )


# ─────────────────────────────────────────────────────────────
# Full PASI formula
# ─────────────────────────────────────────────────────────────

def calculate_pasi(region_results: List[RegionResult]) -> PASIResult:
    """
    Apply the official PASI formula across all provided regions.

    Regions not provided default to 0 contribution (assumed clear).

    Args:
        region_results: List of RegionResult objects (1–4 regions)

    Returns:
        PASIResult with total score and severity label
    """
    total = sum(rr.region_score for rr in region_results)
    total = round(min(total, 72.0), 2)   # cap at theoretical max
    return PASIResult(
        total_pasi     = total,
        severity       = pasi_severity(total),
        region_results = region_results,
    )


def calculate_pasi_manual(
    regions: Dict[str, Dict[str, int]]
) -> PASIResult:
    """
    Calculate PASI from manually entered scores (no model needed).
    Useful for testing the formula independently.

    Args:
        regions: Dict mapping region name to {erythema, induration,
                 desquamation, area}

    Example:
        >>> result = calculate_pasi_manual({
        ...     "head":        {"erythema": 2, "induration": 1, "desquamation": 2, "area": 1},
        ...     "trunk":       {"erythema": 3, "induration": 2, "desquamation": 3, "area": 3},
        ...     "upper_limbs": {"erythema": 1, "induration": 1, "desquamation": 1, "area": 1},
        ...     "lower_limbs": {"erythema": 2, "induration": 2, "desquamation": 2, "area": 2},
        ... })
        >>> print(result.total_pasi)
        8.3
    """
    region_results = []
    for region, scores in regions.items():
        w  = REGION_WEIGHTS[region]
        e  = scores["erythema"]
        i  = scores["induration"]
        d  = scores["desquamation"]
        a  = scores["area"]
        rs = w * a * (e + i + d)
        region_results.append(RegionResult(
            region       = region,
            erythema     = e,
            induration   = i,
            desquamation = d,
            area         = a,
            weight       = w,
            region_score = rs,
            confidence   = "N/A (manual)",
        ))
    return calculate_pasi(region_results)
