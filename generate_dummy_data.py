#!/usr/bin/env python3
"""
generate_dummy_data.py
======================
Generate a synthetic PASI training dataset so you can run and test
the full pipeline without any real clinical images.

Usage:
    python generate_dummy_data.py
    python generate_dummy_data.py --n_images 50 --seed 123
    python generate_dummy_data.py --n_images 20 --out_dir my_data

What it creates:
    data/
    ├── raw/
    │   ├── head/           img_0001.jpg … img_000N.jpg
    │   ├── trunk/          img_000N.jpg …
    │   ├── upper_limbs/    …
    │   └── lower_limbs/    …
    └── annotations/
        └── labels.csv      image_path, region, erythema, induration,
                            desquamation, area

The synthetic images are NOT random noise — their colour, plaque pattern,
and scaling texture are procedurally driven by the assigned scores, so the
model has a real visual signal to fit during the demo training run.
"""

import argparse
import sys
from pathlib import Path

# Allow running from project root without installing the package
sys.path.insert(0, str(Path(__file__).parent))

from pasi.utils import generate_dummy_dataset, plot_score_distribution


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate synthetic PASI training data",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--n_images", type=int, default=40,
                   help="Total images to generate (split evenly across 4 regions)")
    p.add_argument("--out_dir",  type=str, default="data",
                   help="Output directory (creates data/raw/ and data/annotations/)")
    p.add_argument("--seed",     type=int, default=42,
                   help="Random seed for reproducibility")
    p.add_argument("--no_plot",  action="store_true",
                   help="Skip saving the label distribution plot")
    return p.parse_args()


def main():
    args = parse_args()

    print("=" * 55)
    print("  PASI Dummy Dataset Generator")
    print("=" * 55)
    print(f"  Images : {args.n_images} ({args.n_images // 4} per region)")
    print(f"  Output : {args.out_dir}/")
    print(f"  Seed   : {args.seed}")
    print()

    csv_path = generate_dummy_dataset(
        output_dir=args.out_dir,
        n_images=args.n_images,
        seed=args.seed,
    )

    if not args.no_plot:
        Path("results").mkdir(exist_ok=True)
        plot_score_distribution(csv_path, save_path="results/label_distribution.png")

    print()
    print("=" * 55)
    print("  Done! Next step:")
    print()
    print("  python train_pasi.py --epochs 30")
    print("=" * 55)


if __name__ == "__main__":
    main()
