#!/usr/bin/env python3
"""
compare_architectures.py
========================
Benchmark all supported PASI backbone architectures on the same dataset.

Runs a short training loop for each architecture and produces a
comparison table + visual of validation MAE and training speed.

This script answers: "Which backbone works best for MY dataset?"

Usage:
    python generate_dummy_data.py --n_images 40
    python compare_architectures.py

    # Test only fast CPU-friendly architectures
    python compare_architectures.py --archs resnet18 resnet50 efficientnet_b4

    # Full comparison (GPU recommended)
    python compare_architectures.py --archs all --epochs 15

Output:
    results/arch_comparison.csv    — Metrics table
    results/arch_comparison.png    — Bar chart comparison
    results/arch_report.txt        — Human-readable summary

Architecture recommendations by dataset size:
    < 50 images   → resnet18          (fast, forgiving)
    50–200        → resnet50          (literature standard)
    200–500       → efficientnet_b4   (best accuracy/compute)
    500–2000      → efficientnet_b7   (maximum accuracy, GPU)
    > 2000        → vit_b16           (transformer, needs data)

    For area scoring (pixel masks): → unet   (separate script)
    For detection/localisation:     → yolo   (separate script)
"""

import argparse
import time
import sys
from pathlib import Path

import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))

from pasi.model   import PASIModel, ARCH_REGISTRY, list_architectures, get_device
from pasi.dataset import build_dataloaders
from pasi.train   import TrainConfig, PASILoss
from pasi.utils   import set_seed, compute_metrics


# ─────────────────────────────────────────────────────────────
# Architectures available for comparison
# ─────────────────────────────────────────────────────────────

# CPU-safe subset (all run in < 5 min on CPU for 40 images)
FAST_ARCHS = ["resnet18", "resnet50", "efficientnet_b4"]

# Full set (GPU recommended for vit_b16 and efficientnet_b7)
ALL_ARCHS = list(ARCH_REGISTRY.keys())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compare PASI backbone architectures",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--archs",      nargs="+", default=FAST_ARCHS,
                   help="Architectures to compare. Use 'all' for full comparison.")
    p.add_argument("--csv",        type=str, default="data/annotations/labels.csv")
    p.add_argument("--epochs",     type=int, default=10,
                   help="Training epochs per architecture (10 is enough for comparison)")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--seed",       type=int, default=42)
    p.add_argument("--list",       action="store_true",
                   help="Print architecture table and exit")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────
# Single architecture evaluation
# ─────────────────────────────────────────────────────────────

def evaluate_arch(
    arch:         str,
    train_loader: torch.utils.data.DataLoader,
    val_loader:   torch.utils.data.DataLoader,
    epochs:       int,
    device:       torch.device,
) -> dict:
    """
    Train one architecture for `epochs` epochs and return metrics.

    Returns dict with:
        arch, params_M, feat_dim, train_time_s,
        final_val_mae, final_val_rmse,
        erythema_mae, induration_mae, desquamation_mae,
        min_recommended_images, notes
    """
    print(f"\n{'─'*55}")
    print(f"  Testing: {arch}")
    print(f"{'─'*55}")

    try:
        model     = PASIModel(arch=arch, pretrained=True, freeze_backbone=True)
        model     = model.to(device)
        criterion = PASILoss(alpha=0.7)
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=1e-4, weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1e-6
        )

        t_start = time.time()

        for epoch in range(1, epochs + 1):
            # Train
            model.train()
            for imgs, labels, _ in train_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                optimizer.zero_grad()
                loss = criterion(model(imgs), labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

        train_time = time.time() - t_start

        # Validate
        model.eval()
        all_preds, all_targets = [], []
        with torch.no_grad():
            for imgs, labels, _ in val_loader:
                all_preds.append(model(imgs.to(device)).cpu())
                all_targets.append(labels)

        preds   = torch.cat(all_preds)
        targets = torch.cat(all_targets)
        metrics = compute_metrics(preds, targets)

        info     = ARCH_REGISTRY[arch]
        n_params = sum(p.numel() for p in model.parameters())

        result = {
            "arch":                  arch,
            "params_M":              round(n_params / 1e6, 1),
            "feat_dim":              info["feat_dim"],
            "train_time_s":          round(train_time, 1),
            "time_per_epoch_s":      round(train_time / epochs, 1),
            "final_val_mae":         round(metrics["mae"],  4),
            "final_val_rmse":        round(metrics["rmse"], 4),
            "erythema_mae":          round(metrics["erythema_mae"],     4),
            "induration_mae":        round(metrics["induration_mae"],   4),
            "desquamation_mae":      round(metrics["desquamation_mae"], 4),
            "min_recommended_images": info["min_images"],
            "notes":                 info["notes"],
            "status":                "OK",
        }

        print(f"  Val MAE:  {result['final_val_mae']:.4f}  "
              f"({train_time:.0f}s for {epochs} epochs)")
        return result

    except Exception as e:
        print(f"  FAILED: {e}")
        return {
            "arch": arch, "params_M": "—", "feat_dim": "—",
            "train_time_s": "—", "time_per_epoch_s": "—",
            "final_val_mae": "—", "final_val_rmse": "—",
            "erythema_mae": "—", "induration_mae": "—", "desquamation_mae": "—",
            "min_recommended_images": ARCH_REGISTRY.get(arch, {}).get("min_images", "—"),
            "notes": str(e),
            "status": f"FAILED: {e}",
        }


# ─────────────────────────────────────────────────────────────
# Reporting
# ─────────────────────────────────────────────────────────────

def save_comparison_plot(results: list, save_path: str) -> None:
    """
    Bar chart comparing val MAE and training speed across architectures.
    """
    # Filter to successful runs
    ok = [r for r in results if r["status"] == "OK"]
    if not ok:
        print("[Warning] No successful results to plot.")
        return

    archs   = [r["arch"] for r in ok]
    maes    = [r["final_val_mae"] for r in ok]
    times   = [r["time_per_epoch_s"] for r in ok]
    params  = [r["params_M"] for r in ok]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("PASI Architecture Comparison", fontsize=13, fontweight="bold")

    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(archs)))

    # MAE comparison (lower = better)
    ax = axes[0]
    bars = ax.bar(archs, maes, color=colors, edgecolor="white")
    ax.set_title("Validation MAE (↓ lower = better)")
    ax.set_ylabel("MAE (0–4 scale)")
    ax.set_xticklabels(archs, rotation=30, ha="right", fontsize=9)
    for bar, val in zip(bars, maes):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    if maes:
        ax.set_ylim(0, max(maes) * 1.25)

    # Training speed (lower = faster)
    ax = axes[1]
    bars = ax.bar(archs, times, color=colors, edgecolor="white")
    ax.set_title("Time per Epoch (↓ faster)")
    ax.set_ylabel("Seconds / epoch")
    ax.set_xticklabels(archs, rotation=30, ha="right", fontsize=9)
    for bar, val in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.3,
                f"{val:.0f}s", ha="center", va="bottom", fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Parameter count
    ax = axes[2]
    bars = ax.bar(archs, params, color=colors, edgecolor="white")
    ax.set_title("Model Size (params)")
    ax.set_ylabel("Millions of parameters")
    ax.set_xticklabels(archs, rotation=30, ha="right", fontsize=9)
    for bar, val in zip(bars, params):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                f"{val}M", ha="center", va="bottom", fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[Plot] Comparison chart saved → {save_path}")


def save_text_report(results: list, save_path: str, epochs: int) -> None:
    """Save a human-readable architecture comparison report."""
    lines = [
        "=" * 70,
        "  PASI Architecture Comparison Report",
        f"  Epochs per architecture: {epochs}",
        "=" * 70,
        "",
    ]

    # Sort by MAE (best first)
    ok     = sorted([r for r in results if r["status"] == "OK"],
                    key=lambda x: x["final_val_mae"])
    failed = [r for r in results if r["status"] != "OK"]

    if ok:
        lines.append(f"  {'Rank':<5} {'Architecture':<20} {'MAE':>6} {'RMSE':>6} "
                     f"{'Params':>8} {'s/epoch':>8}   Notes")
        lines.append("  " + "-" * 65)
        for i, r in enumerate(ok, 1):
            marker = " ← BEST" if i == 1 else (" ← FASTEST" if r["time_per_epoch_s"] == min(x["time_per_epoch_s"] for x in ok) and i > 1 else "")
            lines.append(
                f"  {i:<5} {r['arch']:<20} {r['final_val_mae']:>6.4f} "
                f"{r['final_val_rmse']:>6.4f} {r['params_M']:>7.1f}M "
                f"{r['time_per_epoch_s']:>7.0f}s{marker}"
            )

    lines += ["", "  Per-output MAE breakdown:", "  " + "-" * 65]
    for r in ok:
        lines.append(
            f"  {r['arch']:<20}  E={r['erythema_mae']:.4f}  "
            f"I={r['induration_mae']:.4f}  D={r['desquamation_mae']:.4f}"
        )

    lines += ["", "  Recommendation for this dataset:"]
    if ok:
        best = ok[0]
        fastest = min(ok, key=lambda x: x["time_per_epoch_s"])
        lines.append(f"    Best accuracy : {best['arch']}  (MAE={best['final_val_mae']:.4f})")
        lines.append(f"    Fastest       : {fastest['arch']}  ({fastest['time_per_epoch_s']:.0f}s/epoch)")

    lines += [
        "",
        "  Architecture selection guide:",
        "    resnet18        → < 50 images, CPU only",
        "    resnet50        → 50–200 images, literature standard",
        "    efficientnet_b4 → 200–500 images, best accuracy/compute",
        "    efficientnet_b7 → > 500 images, needs GPU",
        "    vit_b16         → > 1000 images, needs GPU",
        "    unet            → pixel-level segmentation (Area score)",
        "    yolo            → lesion detection + bounding boxes",
        "",
    ]

    if failed:
        lines += ["  Failed architectures:", "  " + "-" * 30]
        for r in failed:
            lines.append(f"    {r['arch']}: {r['status']}")

    lines.append("=" * 70)
    report = "\n".join(lines)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w") as f:
        f.write(report)

    print(report)
    print(f"\n[Report] Saved → {save_path}")


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    if args.list:
        list_architectures()
        return

    # Resolve 'all' shortcut
    archs = ALL_ARCHS if args.archs == ["all"] else args.archs

    print("=" * 55)
    print("  PASI Architecture Comparison")
    print("=" * 55)
    print(f"  Architectures : {archs}")
    print(f"  Epochs each   : {args.epochs}")
    print(f"  Batch size    : {args.batch_size}")
    print(f"  Dataset       : {args.csv}")

    if not Path(args.csv).exists():
        print(f"\n[Error] CSV not found: {args.csv}")
        print("  Run first: python generate_dummy_data.py")
        sys.exit(1)

    set_seed(args.seed)
    device = get_device()

    train_loader, val_loader = build_dataloaders(
        csv_path   = args.csv,
        root_dir   = ".",
        batch_size = args.batch_size,
        seed       = args.seed,
    )

    results = []
    for arch in archs:
        if arch not in ARCH_REGISTRY:
            print(f"\n[Skip] Unknown architecture: {arch}")
            continue
        result = evaluate_arch(arch, train_loader, val_loader, args.epochs, device)
        results.append(result)

    if not results:
        print("[Error] No architectures evaluated.")
        sys.exit(1)

    # Save outputs
    Path("results").mkdir(exist_ok=True)

    # CSV table
    df = pd.DataFrame(results)
    df.to_csv("results/arch_comparison.csv", index=False)
    print(f"\n[CSV] Comparison table saved → results/arch_comparison.csv")

    # Plot
    save_comparison_plot(results, "results/arch_comparison.png")

    # Text report
    save_text_report(results, "results/arch_report.txt", args.epochs)


if __name__ == "__main__":
    main()
