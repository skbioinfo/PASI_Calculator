#!/usr/bin/env python3
"""
predict_pasi.py
===============
Run PASI inference on one or more images.

Modes:
    Single region  – one image + one region + area score
    Multi-region   – provide images for multiple regions, get total PASI

Usage examples:

    # Single region
    python predict_pasi.py \\
        --image data/raw/trunk/img_0005.jpg \\
        --region trunk \\
        --area 3

    # All four regions (full PASI)
    python predict_pasi.py \\
        --head        data/raw/head/img_0001.jpg        --head_area 1 \\
        --trunk       data/raw/trunk/img_0005.jpg       --trunk_area 3 \\
        --upper_limbs data/raw/upper_limbs/img_0009.jpg --upper_area 2 \\
        --lower_limbs data/raw/lower_limbs/img_0013.jpg --lower_area 2

    # Manual scores (no images — just test the formula)
    python predict_pasi.py --manual

    # Custom model checkpoint
    python predict_pasi.py --image img.jpg --region head --area 1 \\
        --model models/best_model.pth
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from pasi.predict import (
    predict_image,
    calculate_pasi,
    calculate_pasi_manual,
    RegionResult,
    REGION_WEIGHTS,
)


# ─────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="PASI score prediction from skin images",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Single-region mode
    p.add_argument("--image",    type=str, default=None, help="Path to slide/photo image")
    p.add_argument("--region",   type=str, default=None,
                   choices=list(REGION_WEIGHTS.keys()),
                   help="Body region for --image")
    p.add_argument("--area",     type=int, default=1,
                   help="Area score 0–6 for --image region")

    # Multi-region mode
    p.add_argument("--head",        type=str, default=None, help="Head image path")
    p.add_argument("--head_area",   type=int, default=1,    help="Head area 0–6")
    p.add_argument("--trunk",       type=str, default=None, help="Trunk image path")
    p.add_argument("--trunk_area",  type=int, default=1,    help="Trunk area 0–6")
    p.add_argument("--upper_limbs", type=str, default=None, help="Upper limbs image path")
    p.add_argument("--upper_area",  type=int, default=1,    help="Upper limbs area 0–6")
    p.add_argument("--lower_limbs", type=str, default=None, help="Lower limbs image path")
    p.add_argument("--lower_area",  type=int, default=1,    help="Lower limbs area 0–6")

    # Manual formula test
    p.add_argument("--manual", action="store_true",
                   help="Run manual example to test PASI formula (no images)")

    # Model
    p.add_argument("--model",    type=str, default="models/best_model.pth",
                   help="Path to trained model checkpoint")
    p.add_argument("--mc_passes", type=int, default=10,
                   help="Monte Carlo dropout passes for confidence estimation")

    return p.parse_args()


# ─────────────────────────────────────────────────────────────
def run_manual_example():
    """Demonstrate the PASI formula with manually entered scores."""
    print("\n── Manual PASI Formula Test ──────────────────────────")
    print("   (No model required — pure formula calculation)\n")

    example_scores = {
        "head":        {"erythema": 2, "induration": 1, "desquamation": 2, "area": 1},
        "trunk":       {"erythema": 3, "induration": 2, "desquamation": 3, "area": 3},
        "upper_limbs": {"erythema": 1, "induration": 1, "desquamation": 1, "area": 1},
        "lower_limbs": {"erythema": 2, "induration": 2, "desquamation": 2, "area": 2},
    }

    print("   Input scores:")
    for region, scores in example_scores.items():
        print(f"     {region:<14} E={scores['erythema']} I={scores['induration']} "
              f"D={scores['desquamation']} Area={scores['area']}")

    result = calculate_pasi_manual(example_scores)
    print()
    print(result.summary())


# ─────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    # ── Manual formula demo ───────────────────────────────────
    if args.manual:
        run_manual_example()
        return

    # ── Multi-region mode ─────────────────────────────────────
    region_map = {
        "head":        (args.head,        args.head_area),
        "trunk":       (args.trunk,       args.trunk_area),
        "upper_limbs": (args.upper_limbs, args.upper_area),
        "lower_limbs": (args.lower_limbs, args.lower_area),
    }

    multi_images = {r: (img, area)
                    for r, (img, area) in region_map.items()
                    if img is not None}

    # Single-region shortcut → fold into multi dict
    if args.image and args.region:
        multi_images[args.region] = (args.image, args.area)

    if not multi_images:
        print("[Error] Provide --image + --region, or per-region flags, or --manual")
        print("        Run: python predict_pasi.py --help")
        sys.exit(1)

    # ── Check model exists ────────────────────────────────────
    if not Path(args.model).exists():
        print(f"[Error] Model not found: {args.model}")
        print("        Train first: python train_pasi.py")
        sys.exit(1)

    # ── Run inference ─────────────────────────────────────────
    print("\n── PASI Prediction ───────────────────────────────────")
    region_results = []

    for region, (img_path, area) in multi_images.items():
        if not Path(img_path).exists():
            print(f"[Warning] Image not found, skipping: {img_path}")
            continue

        print(f"  Analysing {region} ({img_path}) …", end=" ", flush=True)
        rr = predict_image(
            image_path = img_path,
            region     = region,
            area       = area,
            model_path = args.model,
            n_passes   = args.mc_passes,
        )
        region_results.append(rr)
        print(f"E={rr.erythema} I={rr.induration} D={rr.desquamation} "
              f"[{rr.confidence} conf]")

    if not region_results:
        print("[Error] No valid images processed.")
        sys.exit(1)

    # ── Calculate total PASI ──────────────────────────────────
    result = calculate_pasi(region_results)
    print()
    print(result.summary())

    # ── Disclaimer ────────────────────────────────────────────
    print("\n⚠  Research use only. Not validated for clinical diagnosis.\n")


if __name__ == "__main__":
    main()
