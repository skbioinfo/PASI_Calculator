"""
train.py
========
Training and validation loop for the PASI regression model.

Features:
    - MSE loss with optional L1 regularisation
    - CosineAnnealingLR learning rate schedule
    - Early stopping with configurable patience
    - Best-model checkpointing (saves the epoch with lowest val MAE)
    - Per-epoch metrics: MSE, MAE, per-output breakdown
    - Training history saved to results/history.csv
"""

import time
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .model import PASIModel, get_device
from .utils import compute_metrics, plot_training_curves


# ─────────────────────────────────────────────────────────────
# Loss function
# ─────────────────────────────────────────────────────────────

class PASILoss(nn.Module):
    """
    Combined MSE + MAE loss for PASI regression.

    MSE penalises large errors heavily (good for outliers).
    MAE provides robust gradient signal for small datasets.
    alpha controls the mix: loss = alpha*MSE + (1-alpha)*MAE

    Args:
        alpha: Weight for MSE component (0.0 → pure MAE, 1.0 → pure MSE)
    """
    def __init__(self, alpha: float = 0.7):
        super().__init__()
        self.alpha = alpha
        self.mse   = nn.MSELoss()
        self.mae   = nn.L1Loss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.alpha * self.mse(pred, target) + (1 - self.alpha) * self.mae(pred, target)


# ─────────────────────────────────────────────────────────────
# Training config dataclass
# ─────────────────────────────────────────────────────────────

class TrainConfig:
    """
    All hyperparameters in one place for easy experimentation.

    Attributes:
        epochs        : Maximum training epochs
        lr            : Initial learning rate
        batch_size    : Samples per batch
        weight_decay  : L2 regularisation (Adam)
        patience      : Early stopping patience (epochs without improvement)
        min_delta     : Minimum val MAE improvement to count as progress
        loss_alpha    : MSE weight in combined loss
        save_dir      : Directory for checkpoints and results
        freeze_epochs : Epochs to train with frozen backbone before unfreezing
    """
    def __init__(
        self,
        epochs:        int   = 30,
        lr:            float = 1e-4,
        batch_size:    int   = 8,
        weight_decay:  float = 1e-4,
        patience:      int   = 10,
        min_delta:     float = 1e-3,
        loss_alpha:    float = 0.7,
        save_dir:      str   = "models",
        freeze_epochs: int   = 5,
    ):
        self.epochs        = epochs
        self.lr            = lr
        self.batch_size    = batch_size
        self.weight_decay  = weight_decay
        self.patience      = patience
        self.min_delta     = min_delta
        self.loss_alpha    = loss_alpha
        self.save_dir      = Path(save_dir)
        self.freeze_epochs = freeze_epochs
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict:
        return {k: str(v) if isinstance(v, Path) else v
                for k, v in self.__dict__.items()}


# ─────────────────────────────────────────────────────────────
# Early stopping
# ─────────────────────────────────────────────────────────────

class EarlyStopping:
    """
    Stops training when validation MAE stops improving.

    Args:
        patience  : Epochs to wait before stopping
        min_delta : Minimum improvement to reset counter
    """
    def __init__(self, patience: int = 10, min_delta: float = 1e-3):
        self.patience   = patience
        self.min_delta  = min_delta
        self.counter    = 0
        self.best_score = float("inf")
        self.should_stop = False

    def step(self, val_loss: float) -> bool:
        """
        Returns True if training should stop.
        """
        if val_loss < self.best_score - self.min_delta:
            self.best_score = val_loss
            self.counter    = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


# ─────────────────────────────────────────────────────────────
# One epoch: training
# ─────────────────────────────────────────────────────────────

def train_one_epoch(
    model:      PASIModel,
    loader:     DataLoader,
    optimizer:  torch.optim.Optimizer,
    criterion:  nn.Module,
    device:     torch.device,
    epoch:      int,
) -> Dict[str, float]:
    """
    Run one full pass over the training data.

    Returns dict with keys: loss, mse, mae, erythema_mae, induration_mae, desquamation_mae
    """
    model.train()
    total_loss = 0.0
    all_preds, all_targets = [], []

    pbar = tqdm(loader, desc=f"Epoch {epoch:03d} [Train]", leave=False, ncols=80)

    for images, labels, _ in pbar:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        preds = model(images)
        loss  = criterion(preds, labels)
        loss.backward()

        # Gradient clipping — prevents exploding gradients on small batches
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_loss += loss.item() * images.size(0)
        all_preds.append(preds.detach().cpu())
        all_targets.append(labels.detach().cpu())

        pbar.set_postfix(loss=f"{loss.item():.4f}")

    all_preds   = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    metrics     = compute_metrics(all_preds, all_targets)
    metrics["loss"] = total_loss / len(loader.dataset)
    return metrics


# ─────────────────────────────────────────────────────────────
# One epoch: validation
# ─────────────────────────────────────────────────────────────

@torch.no_grad()
def validate(
    model:     PASIModel,
    loader:    DataLoader,
    criterion: nn.Module,
    device:    torch.device,
    epoch:     int,
) -> Dict[str, float]:
    """
    Run one full pass over the validation data without gradient updates.

    Returns same metric dict as train_one_epoch.
    """
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []

    pbar = tqdm(loader, desc=f"Epoch {epoch:03d} [Val]  ", leave=False, ncols=80)

    for images, labels, _ in pbar:
        images = images.to(device)
        labels = labels.to(device)

        preds = model(images)
        loss  = criterion(preds, labels)

        total_loss += loss.item() * images.size(0)
        all_preds.append(preds.cpu())
        all_targets.append(labels.cpu())

    all_preds   = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    metrics     = compute_metrics(all_preds, all_targets)
    metrics["loss"] = total_loss / len(loader.dataset)
    return metrics


# ─────────────────────────────────────────────────────────────
# Main training function
# ─────────────────────────────────────────────────────────────

def train(
    model:        PASIModel,
    train_loader: DataLoader,
    val_loader:   DataLoader,
    config:       TrainConfig,
    resume_from:  Optional[str] = None,
) -> Dict[str, List]:
    """
    Full training loop with early stopping, LR scheduling, and checkpointing.

    Args:
        model        : Initialised PASIModel
        train_loader : Training DataLoader
        val_loader   : Validation DataLoader
        config       : TrainConfig with all hyperparameters
        resume_from  : Path to checkpoint .pth to resume from

    Returns:
        history dict with train/val metrics per epoch
    """
    device    = get_device()
    model     = model.to(device)
    criterion = PASILoss(alpha=config.loss_alpha)
    stopper   = EarlyStopping(patience=config.patience, min_delta=config.min_delta)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr           = config.lr,
        weight_decay = config.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.epochs, eta_min=1e-6
    )

    # ── Resume from checkpoint ────────────────────────────────
    start_epoch   = 1
    best_val_mae  = float("inf")

    if resume_from and Path(resume_from).exists():
        ckpt = torch.load(resume_from, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch  = ckpt["epoch"] + 1
        best_val_mae = ckpt.get("val_mae", float("inf"))
        print(f"[Resume] Loaded checkpoint from epoch {ckpt['epoch']}")

    # ── Training history ──────────────────────────────────────
    history: Dict[str, List] = {
        "epoch": [], "train_loss": [], "val_loss": [],
        "train_mae": [], "val_mae": [],
        "erythema_mae": [], "induration_mae": [], "desquamation_mae": [],
        "lr": [],
    }

    print(f"\n{'='*60}")
    print(f" PASI Model Training")
    print(f" Epochs: {config.epochs} | LR: {config.lr} | Batch: {config.batch_size}")
    params = model.count_trainable_params()
    print(f" Trainable params: {params['trainable']:,} / {params['total']:,}")
    print(f"{'='*60}\n")

    t_start = time.time()

    for epoch in range(start_epoch, config.epochs + 1):
        # ── Progressive unfreezing ────────────────────────────
        if epoch == config.freeze_epochs + 1:
            model.unfreeze_backbone(layers=2)
            # Re-create optimizer with lower LR for backbone layers
            optimizer = torch.optim.AdamW(
                [
                    {"params": model.backbone.parameters(), "lr": config.lr * 0.1},
                    {"params": model.head.parameters(),     "lr": config.lr},
                ],
                weight_decay=config.weight_decay,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=config.epochs - epoch, eta_min=1e-6
            )
            print(f"\n[Epoch {epoch}] Unfroze backbone layers 3–4 (lr×0.1)")

        # ── Train + validate ──────────────────────────────────
        train_metrics = train_one_epoch(model, train_loader, optimizer, criterion, device, epoch)
        val_metrics   = validate(model, val_loader, criterion, device, epoch)
        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        val_mae    = val_metrics["mae"]

        # ── Logging ───────────────────────────────────────────
        print(
            f"Epoch {epoch:03d}/{config.epochs} | "
            f"Train Loss: {train_metrics['loss']:.4f}  MAE: {train_metrics['mae']:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f}  MAE: {val_mae:.4f} | "
            f"LR: {current_lr:.2e}"
        )

        # ── History ───────────────────────────────────────────
        history["epoch"].append(epoch)
        history["train_loss"].append(round(train_metrics["loss"], 5))
        history["val_loss"].append(round(val_metrics["loss"], 5))
        history["train_mae"].append(round(train_metrics["mae"], 5))
        history["val_mae"].append(round(val_mae, 5))
        history["erythema_mae"].append(round(val_metrics["erythema_mae"], 5))
        history["induration_mae"].append(round(val_metrics["induration_mae"], 5))
        history["desquamation_mae"].append(round(val_metrics["desquamation_mae"], 5))
        history["lr"].append(current_lr)

        # ── Checkpoint: save best model ───────────────────────
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_path    = config.save_dir / "best_model.pth"
            torch.save({
                "epoch":           epoch,
                "model_state":     model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_mae":         val_mae,
                "config":          config.to_dict(),
            }, best_path)
            print(f"  ✓ New best model saved (val MAE = {val_mae:.4f})")

        # ── Early stopping ────────────────────────────────────
        if stopper.step(val_mae):
            print(f"\n[Early Stop] No improvement for {config.patience} epochs. Stopping.")
            break

    # ── Final checkpoint ──────────────────────────────────────
    final_path = config.save_dir / "last_model.pth"
    torch.save({
        "epoch":       epoch,
        "model_state": model.state_dict(),
        "val_mae":     val_mae,
        "config":      config.to_dict(),
    }, final_path)

    elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f" Training complete in {elapsed/60:.1f} min")
    print(f" Best val MAE:  {best_val_mae:.4f}  ({best_val_mae*4:.3f} on 0–4 scale)")
    print(f" Best model:    {best_path}")
    print(f"{'='*60}")

    # ── Save history ──────────────────────────────────────────
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    import pandas as pd
    pd.DataFrame(history).to_csv(results_dir / "history.csv", index=False)
    plot_training_curves(history, save_path=str(results_dir / "training_curves.png"))

    return history
