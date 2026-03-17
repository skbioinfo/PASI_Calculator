#!/usr/bin/env python3
"""
train_pasi.py
=============
Main entry point for training the PASI ResNet18 regression model.

Workflow:
    1. Load + split dataset (80% train / 20% val)
    2. Initialise ResNet18 with frozen backbone
    3. Train head for `--freeze_epochs` epochs
    4. Unfreeze top 2 ResNet layer groups, fine-tune at lower LR
    5. Early stopping + best-model checkpointing
    6. Evaluate on validation set, save plots

Usage:
    # Quick demo run (dummy data must exist first)
    python generate_dummy_data.py --n_images 40
    python train_pasi.py

    # Custom run
    python train_pasi.py --epochs 50 --lr 5e-5 --batch_size 4

    # Resume from checkpoint
    python train_pasi.py --resume models/last_model.pth

Outputs:
    models/best_model.pth          – best checkpoint by val MAE
    models/last_model.pth          – final epoch checkpoint
    results/training_curves.png    – loss + MAE plots
    results/prediction_scatter.png – predicted vs true scatter
    results/history.csv            – per-epoch metrics table
"""

import argparse
import sys
from pathlib import Path

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from pasi.model   import PASIModel, get_device
from pasi.dataset import build_dataloaders
from pasi.train   import TrainConfig, train
from pasi.utils   import set_seed, plot_prediction_scatter, compute_metrics


# ─────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train PASI multi-architecture regression model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--arch",          type=str,   default="resnet18",
                   choices=["resnet18","resnet50","resnet101",
                            "efficientnet_b4","efficientnet_b7",
                            "vgg16","vgg19","vit_b16"],
                   help="Backbone architecture (see --list_archs)")
    p.add_argument("--list_archs",    action="store_true",
                   help="Print architecture comparison table and exit")
    p.add_argument("--csv",           type=str,   default="data/annotations/labels.csv",
                   help="Path to annotations CSV")
    p.add_argument("--epochs",        type=int,   default=30,
                   help="Maximum training epochs")
    p.add_argument("--lr",            type=float, default=1e-4,
                   help="Initial learning rate")
    p.add_argument("--batch_size",    type=int,   default=8,
                   help="Batch size")
    p.add_argument("--val_split",     type=float, default=0.2,
                   help="Fraction of data for validation")
    p.add_argument("--patience",      type=int,   default=10,
                   help="Early stopping patience (epochs)")
    p.add_argument("--freeze_epochs", type=int,   default=5,
                   help="Epochs to keep backbone frozen before fine-tuning")
    p.add_argument("--weight_decay",  type=float, default=1e-4)
    p.add_argument("--seed",          type=int,   default=42)
    p.add_argument("--save_dir",      type=str,   default="models")
    p.add_argument("--resume",        type=str,   default=None,
                   help="Path to checkpoint to resume from")
    p.add_argument("--no_pretrained", action="store_true",
                   help="Train from random weights (not recommended)")
    p.add_argument("--freeze_backbone", action="store_true",
                   help="Keep backbone frozen for entire training (head-only)")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate_and_plot(model, val_loader, device, save_dir: str = "results"):
    """Run full validation pass and save prediction scatter plot."""
    Path(save_dir).mkdir(exist_ok=True)
    model.eval()
    all_preds, all_targets = [], []

    for images, labels, _ in val_loader:
        preds = model(images.to(device)).cpu()
        all_preds.append(preds)
        all_targets.append(labels)

    preds_cat   = torch.cat(all_preds)
    targets_cat = torch.cat(all_targets)

    # Denormalise to 0–4 for the scatter plot
    p = (preds_cat   * 4.0).numpy()
    t = (targets_cat * 4.0).numpy()

    plot_prediction_scatter(p, t, save_path=f"{save_dir}/prediction_scatter.png")

    metrics = compute_metrics(preds_cat, targets_cat)
    print("\n── Final Validation Metrics ──────────────────────")
    print(f"  Overall MAE  : {metrics['mae']:.4f}  (on 0–4 scale)")
    print(f"  Overall RMSE : {metrics['rmse']:.4f}")
    print(f"  Erythema MAE : {metrics['erythema_mae']:.4f}")
    print(f"  Induration   : {metrics['induration_mae']:.4f}")
    print(f"  Desquamation : {metrics['desquamation_mae']:.4f}")
    print("──────────────────────────────────────────────────\n")
    return metrics


# ─────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    set_seed(args.seed)

    # ── Architecture list ─────────────────────────────────────
    if args.list_archs:
        from pasi.model import list_architectures
        list_architectures()
        sys.exit(0)

    # ── Validate CSV exists ───────────────────────────────────
    if not Path(args.csv).exists():
        print(f"[Error] Labels CSV not found: {args.csv}")
        print("        Run first:  python generate_dummy_data.py")
        sys.exit(1)

    # ── Build data loaders ────────────────────────────────────
    print(f"\n[Data] Loading from {args.csv}")
    train_loader, val_loader = build_dataloaders(
        csv_path   = args.csv,
        root_dir   = ".",
        batch_size = args.batch_size,
        val_split  = args.val_split,
        seed       = args.seed,
    )
    print(f"[Data] Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    # ── Build model ───────────────────────────────────────────
    model = PASIModel(
        arch            = args.arch,
        pretrained      = not args.no_pretrained,
        freeze_backbone = True,   # always start frozen; unfreeze later
    )

    # ── Training config ───────────────────────────────────────
    config = TrainConfig(
        epochs        = args.epochs,
        lr            = args.lr,
        batch_size    = args.batch_size,
        weight_decay  = args.weight_decay,
        patience      = args.patience,
        save_dir      = args.save_dir,
        freeze_epochs = args.freeze_epochs,
    )

    # ── Train ─────────────────────────────────────────────────
    history = train(
        model        = model,
        train_loader = train_loader,
        val_loader   = val_loader,
        config       = config,
        resume_from  = args.resume,
    )

    # ── Post-training evaluation ──────────────────────────────
    device     = get_device()
    best_ckpt  = Path(args.save_dir) / "best_model.pth"
    ckpt       = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)

    evaluate_and_plot(model, val_loader, device)

    print("Training complete.")
    print(f"  Best model  → {best_ckpt}")
    print(f"  Results     → results/")
    print()
    print("Next step — predict on a new image:")
    print("  python predict_pasi.py --image path/to/image.jpg --region trunk --area 2")


if __name__ == "__main__":
    main()
