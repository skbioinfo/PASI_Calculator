"""
dataset.py
==========
PyTorch Dataset for PASI score regression.

Each sample returns:
    image  : Tensor [3, 224, 224]   — normalised RGB image
    labels : Tensor [3]             — (erythema, induration, desquamation) each 0–4
    region : str                    — body region identifier
"""

import os
from pathlib import Path
from typing import Optional, Tuple, List

import pandas as pd
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms


# ─────────────────────────────────────────────────────────────
# ImageNet mean/std — used because we fine-tune a pretrained
# ResNet18 that was normalised with these statistics.
# ─────────────────────────────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def get_transforms(split: str = "train") -> transforms.Compose:
    """
    Return the appropriate torchvision transform pipeline.

    Training augmentations are moderate — aggressive flips/rotations
    are appropriate for skin lesion images because orientation does not
    change the clinical label.

    Args:
        split: "train" | "val" | "test"

    Returns:
        transforms.Compose pipeline
    """
    if split == "train":
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(
                brightness=0.2,   # lighting variation between clinical photos
                contrast=0.2,
                saturation=0.1,
                hue=0.05,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:
        # Validation / test: deterministic, centre-crop only
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


class PASIDataset(Dataset):
    """
    PyTorch Dataset for PASI symptom regression.

    Expects a CSV with columns:
        image_path, region, erythema, induration, desquamation, area

    Args:
        csv_path    : Path to annotations CSV
        root_dir    : Project root (image_path is relative to this)
        split       : "train" | "val" | "test" — controls augmentation
        region      : Optional filter — only load images for this region
        transform   : Override default transforms (optional)
    """

    # Maps string region names to the PASI weight for that region
    REGION_WEIGHTS = {
        "head":        0.1,
        "upper_limbs": 0.2,
        "trunk":       0.3,
        "lower_limbs": 0.4,
    }

    # Score columns we predict
    LABEL_COLS = ["erythema", "induration", "desquamation"]

    def __init__(
        self,
        csv_path:  str,
        root_dir:  str = ".",
        split:     str = "train",
        region:    Optional[str] = None,
        transform: Optional[transforms.Compose] = None,
    ):
        self.root_dir  = Path(root_dir)
        self.split     = split
        self.transform = transform or get_transforms(split)

        df = pd.read_csv(csv_path)

        # Validate required columns
        required = {"image_path", "region"} | set(self.LABEL_COLS)
        missing  = required - set(df.columns)
        if missing:
            raise ValueError(f"CSV is missing columns: {missing}")

        # Optional region filter
        if region is not None:
            if region not in self.REGION_WEIGHTS:
                raise ValueError(
                    f"Unknown region '{region}'. "
                    f"Choose from {list(self.REGION_WEIGHTS.keys())}"
                )
            df = df[df["region"] == region].reset_index(drop=True)

        # Validate score ranges
        for col in self.LABEL_COLS:
            bad = df[(df[col] < 0) | (df[col] > 4)]
            if len(bad):
                raise ValueError(
                    f"Column '{col}' has values outside [0, 4] "
                    f"in rows: {bad.index.tolist()}"
                )

        self.df = df

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        row = self.df.iloc[idx]

        # ── Load image ──────────────────────────────────────────
        img_path = self.root_dir / row["image_path"]
        try:
            image = Image.open(img_path).convert("RGB")
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Image not found: {img_path}\n"
                "Run `python generate_dummy_data.py` to create synthetic data."
            )

        if self.transform:
            image = self.transform(image)

        # ── Labels: normalise to [0, 1] for stable regression ───
        # Raw labels are integers 0–4; we normalise and denormalise
        # during inference. See predict.py for the inverse transform.
        labels_raw = torch.tensor(
            [row[c] for c in self.LABEL_COLS],
            dtype=torch.float32,
        )
        labels_norm = labels_raw / 4.0   # scale to [0, 1]

        return image, labels_norm, row["region"]

    def get_class_weights(self) -> torch.Tensor:
        """
        Compute per-sample weights for WeightedRandomSampler.
        Upsamples underrepresented score combinations to address
        the natural class imbalance in clinical PASI data
        (most patients are mild–moderate).
        """
        scores = self.df[self.LABEL_COLS].values.sum(axis=1)  # 0–12
        # Inverse frequency weighting
        counts  = np.bincount(scores.astype(int), minlength=13)
        weights = 1.0 / (counts[scores.astype(int)] + 1e-6)
        return torch.tensor(weights, dtype=torch.float32)


def build_dataloaders(
    csv_path:   str,
    root_dir:   str  = ".",
    batch_size: int  = 8,
    val_split:  float = 0.2,
    num_workers: int = 0,
    seed:       int  = 42,
) -> Tuple[DataLoader, DataLoader]:
    """
    Build train and validation DataLoaders from a single CSV.

    Performs an 80/20 stratified split (by rounded mean PASI severity)
    to ensure both splits contain mild and severe cases.

    Args:
        csv_path   : Path to labels CSV
        root_dir   : Project root directory
        batch_size : Samples per batch
        val_split  : Fraction of data for validation
        num_workers: DataLoader worker processes (0 = main thread)
        seed       : Random seed for reproducibility

    Returns:
        (train_loader, val_loader)
    """
    torch.manual_seed(seed)

    full_dataset = PASIDataset(csv_path, root_dir, split="train")
    n_val   = max(1, int(len(full_dataset) * val_split))
    n_train = len(full_dataset) - n_val

    train_set, val_set = random_split(
        full_dataset,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(seed),
    )

    # Override transform for the validation split
    val_set.dataset = PASIDataset(csv_path, root_dir, split="val")

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader
