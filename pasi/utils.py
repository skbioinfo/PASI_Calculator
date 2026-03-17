"""
utils.py
========
Metrics, visualisation helpers, and synthetic dummy-data generator.

Sections:
    1. Metrics          – MAE, MSE, per-output breakdown
    2. Plotting         – training curves, prediction scatter plots
    3. Dummy data       – synthetic image + label generator for testing
"""

import os
import random
import csv
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")          # headless – works without a display
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageDraw, ImageFilter


# ═══════════════════════════════════════════════════════════════
# 1. METRICS
# ═══════════════════════════════════════════════════════════════

LABEL_NAMES = ["erythema", "induration", "desquamation"]


def compute_metrics(
    preds:   torch.Tensor,   # [N, 3] normalised 0–1
    targets: torch.Tensor,   # [N, 3] normalised 0–1
) -> Dict[str, float]:
    """
    Compute regression metrics on normalised predictions.

    All MAE / MSE values are reported on the **original 0–4 scale**
    so they are directly interpretable as PASI score errors.

    Args:
        preds   : Model output, shape [N, 3], values in [0, 1]
        targets : Ground truth, shape [N, 3], values in [0, 1]

    Returns:
        dict with keys: mae, mse, rmse, erythema_mae, induration_mae,
                        desquamation_mae
    """
    # Denormalise to 0–4 scale for interpretable numbers
    p = preds.float()   * 4.0
    t = targets.float() * 4.0

    abs_err = (p - t).abs()
    sq_err  = (p - t) ** 2

    metrics = {
        "mae":  float(abs_err.mean()),
        "mse":  float(sq_err.mean()),
        "rmse": float(sq_err.mean().sqrt()),
    }

    for i, name in enumerate(LABEL_NAMES):
        metrics[f"{name}_mae"] = float(abs_err[:, i].mean())

    return metrics


def mean_absolute_error_pasi(
    pred_pasi:   List[float],
    target_pasi: List[float],
) -> float:
    """MAE between predicted and ground-truth total PASI scores."""
    return float(np.mean(np.abs(np.array(pred_pasi) - np.array(target_pasi))))


# ═══════════════════════════════════════════════════════════════
# 2. PLOTTING
# ═══════════════════════════════════════════════════════════════

def plot_training_curves(
    history:   Dict[str, List],
    save_path: str = "results/training_curves.png",
) -> None:
    """
    Plot train/val loss and MAE curves side-by-side.
    Saves to disk; does not open a window (headless safe).

    Args:
        history   : Dict returned by train() with per-epoch lists
        save_path : Output PNG path
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("PASI Model Training Progress", fontsize=13, fontweight="bold")

    epochs = history["epoch"]

    # Loss
    ax = axes[0]
    ax.plot(epochs, history["train_loss"], label="Train", color="#2c7bb6", linewidth=2)
    ax.plot(epochs, history["val_loss"],   label="Val",   color="#d7191c", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Combined Loss (MSE + MAE)")
    ax.legend()
    ax.grid(alpha=0.3)

    # MAE
    ax = axes[1]
    ax.plot(epochs, history["train_mae"],        label="Train MAE",       color="#2c7bb6", linewidth=2)
    ax.plot(epochs, history["val_mae"],          label="Val MAE",         color="#d7191c", linewidth=2)
    ax.plot(epochs, history["erythema_mae"],     label="Erythema",        color="#abdda4", linewidth=1.2, linestyle="--")
    ax.plot(epochs, history["induration_mae"],   label="Induration",      color="#fdae61", linewidth=1.2, linestyle="--")
    ax.plot(epochs, history["desquamation_mae"], label="Desquamation",    color="#9e0142", linewidth=1.2, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MAE (0–4 scale)")
    ax.set_title("Mean Absolute Error per Output")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Training curves saved → {save_path}")


def plot_prediction_scatter(
    preds:     np.ndarray,   # [N, 3] denormalised 0–4
    targets:   np.ndarray,   # [N, 3] denormalised 0–4
    save_path: str = "results/prediction_scatter.png",
) -> None:
    """
    Scatter plot: predicted vs. ground-truth for E, I, D.
    Includes identity line and Pearson r annotation.

    Args:
        preds     : Predicted scores [N, 3] on 0–4 scale
        targets   : True scores [N, 3] on 0–4 scale
        save_path : Output PNG path
    """
    from scipy.stats import pearsonr
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle("Predicted vs. Ground Truth (Validation Set)", fontsize=12, fontweight="bold")

    colors = ["#e41a1c", "#377eb8", "#4daf4a"]

    for i, (name, color) in enumerate(zip(LABEL_NAMES, colors)):
        ax  = axes[i]
        p   = preds[:, i]
        t   = targets[:, i]
        r, _ = pearsonr(p, t) if len(p) > 2 else (0.0, 1.0)

        ax.scatter(t, p, alpha=0.7, color=color, edgecolors="white", s=60)
        # Identity line
        lims = [-0.3, 4.3]
        ax.plot(lims, lims, "k--", linewidth=1, alpha=0.5, label="Perfect prediction")
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.set_xlabel(f"True {name.capitalize()}", fontsize=10)
        ax.set_ylabel(f"Predicted {name.capitalize()}", fontsize=10)
        ax.set_title(f"{name.capitalize()}\nr = {r:.3f}", fontsize=11)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Scatter plot saved → {save_path}")


def plot_score_distribution(
    csv_path:  str,
    save_path: str = "results/label_distribution.png",
) -> None:
    """
    Bar charts of label distribution in the dataset.
    Helps identify class imbalance before training.

    Args:
        csv_path  : Path to annotations CSV
        save_path : Output PNG path
    """
    import pandas as pd
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    df  = pd.read_csv(csv_path)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle("Label Distribution in Dataset", fontsize=12, fontweight="bold")
    colors = ["#e41a1c", "#377eb8", "#4daf4a"]

    for i, (col, color) in enumerate(zip(LABEL_NAMES, colors)):
        ax = axes[i]
        counts = df[col].value_counts().sort_index()
        ax.bar(counts.index, counts.values, color=color, edgecolor="white", width=0.6)
        ax.set_xlabel(f"{col.capitalize()} Score (0–4)")
        ax.set_ylabel("Count")
        ax.set_title(col.capitalize())
        ax.set_xticks(range(5))
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Label distribution saved → {save_path}")


# ═══════════════════════════════════════════════════════════════
# 3. DUMMY DATA GENERATOR
# ═══════════════════════════════════════════════════════════════

# Colour palette that simulates H&E / clinical skin photo appearance.
# Higher severity scores → more saturated red / darker plaques.
_SKIN_BASE_COLOURS = [
    (210, 180, 150),   # light skin
    (190, 140, 110),   # medium skin
    (160, 110,  80),   # darker skin
]

_ERYTHEMA_TINT   = (220,  60,  60)   # red
_INDURATION_TINT = (130,  90,  70)   # dark plaque
_SCALE_TINT      = (220, 210, 200)   # silvery scale


def _blend(base: Tuple, tint: Tuple, alpha: float) -> Tuple:
    """Linear interpolation between two RGB colours."""
    return tuple(int(b + (t - b) * alpha) for b, t in zip(base, tint))


def generate_dummy_image(
    erythema:     int,
    induration:   int,
    desquamation: int,
    size:         int = 224,
    seed:         Optional[int] = None,
) -> Image.Image:
    """
    Generate a synthetic 224×224 skin lesion image.

    The visual appearance is programmatically linked to the scores:
        - Erythema     → redder background
        - Induration   → darker central plaque
        - Desquamation → lighter silvery patches on top

    This ensures the model has *something real to learn* in the
    dummy dataset rather than fitting random noise.

    Args:
        erythema     : 0–4
        induration   : 0–4
        desquamation : 0–4
        size         : Output image size in pixels
        seed         : Random seed for reproducibility

    Returns:
        PIL Image (RGB)
    """
    if seed is not None:
        random.seed(seed)

    rng = random.Random(seed)

    # Pick a base skin tone
    base = rng.choice(_SKIN_BASE_COLOURS)

    # Build background colour from erythema score
    e_alpha = erythema / 4.0
    bg      = _blend(base, _ERYTHEMA_TINT, e_alpha * 0.6)
    img     = Image.new("RGB", (size, size), color=bg)
    draw    = ImageDraw.Draw(img)

    # Add noise texture to simulate skin surface
    noise_arr = np.random.RandomState(seed).randint(
        -15, 15, (size, size, 3), dtype=np.int32
    )
    noise_img = Image.fromarray(
        np.clip(np.array(img, dtype=np.int32) + noise_arr, 0, 255).astype(np.uint8)
    )
    img = noise_img

    # Central plaque (induration)
    if induration > 0:
        draw  = ImageDraw.Draw(img)
        i_alpha = induration / 4.0
        plaque_colour = _blend(bg, _INDURATION_TINT, i_alpha * 0.7)
        cx, cy  = size // 2, size // 2
        r       = int(size * 0.15 * (0.5 + i_alpha))
        n_spots = induration + 1
        for _ in range(n_spots):
            px = cx + rng.randint(-size // 4, size // 4)
            py = cy + rng.randint(-size // 4, size // 4)
            pr = rng.randint(r // 2, r)
            draw.ellipse([px - pr, py - pr, px + pr, py + pr], fill=plaque_colour)

    # Scaling patches (desquamation) on top
    if desquamation > 0:
        draw    = ImageDraw.Draw(img)
        d_alpha = desquamation / 4.0
        scale_colour = _blend(bg, _SCALE_TINT, d_alpha * 0.8)
        n_scales = desquamation * 3
        for _ in range(n_scales):
            sx = rng.randint(10, size - 10)
            sy = rng.randint(10, size - 10)
            sw = rng.randint(5, 20)
            sh = rng.randint(3, 10)
            draw.ellipse([sx, sy, sx + sw, sy + sh], fill=scale_colour)

    # Light Gaussian blur to simulate camera focus
    img = img.filter(ImageFilter.GaussianBlur(radius=1.0))
    return img


def generate_dummy_dataset(
    output_dir: str  = "data",
    n_images:   int  = 40,
    seed:       int  = 42,
) -> str:
    """
    Generate a complete dummy dataset with images and a labels CSV.

    Creates:
        data/raw/{region}/img_NNNN.jpg   — synthetic images
        data/annotations/labels.csv      — matching labels

    The score distribution is designed to be realistic:
        - ~40% mild (scores 0–1)
        - ~40% moderate (scores 2–3)
        - ~20% severe (score 4)

    Args:
        output_dir : Project root directory
        n_images   : Total number of images (recommend 40–200)
        seed       : Random seed

    Returns:
        Path to generated labels CSV
    """
    random.seed(seed)
    np.random.seed(seed)

    root       = Path(output_dir)
    ann_dir    = root / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    csv_path   = ann_dir / "labels.csv"
    regions    = ["head", "trunk", "upper_limbs", "lower_limbs"]

    # Realistic score distribution: weighted towards mild–moderate
    def sample_score() -> int:
        return int(np.random.choice([0, 1, 2, 3, 4], p=[0.10, 0.30, 0.30, 0.20, 0.10]))

    def sample_area() -> int:
        return int(np.random.choice([0, 1, 2, 3, 4, 5, 6], p=[0.05, 0.25, 0.30, 0.20, 0.10, 0.05, 0.05]))

    rows       = []
    img_count  = 0

    per_region = max(1, n_images // len(regions))

    for region in regions:
        img_dir = root / "raw" / region
        img_dir.mkdir(parents=True, exist_ok=True)

        for j in range(per_region):
            img_count += 1
            e = sample_score()
            i = sample_score()
            d = sample_score()
            a = sample_area()

            img = generate_dummy_image(e, i, d, seed=seed + img_count)
            fname    = f"img_{img_count:04d}.jpg"
            img_path = img_dir / fname
            img.save(img_path, quality=90)

            rows.append({
                "image_path":    str(Path("data") / "raw" / region / fname),
                "region":        region,
                "erythema":      e,
                "induration":    i,
                "desquamation":  d,
                "area":          a,
            })

    # Write CSV
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"[DummyData] Generated {img_count} images across {len(regions)} regions")
    print(f"[DummyData] Labels saved → {csv_path}")
    return str(csv_path)


# ═══════════════════════════════════════════════════════════════
# 4. REPRODUCIBILITY
# ═══════════════════════════════════════════════════════════════

def set_seed(seed: int = 42) -> None:
    """
    Set all random seeds for full reproducibility.
    Call this at the start of train_pasi.py.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False
