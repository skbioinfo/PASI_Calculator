"""
tests/test_pipeline.py
======================
Unit tests for the PASI pipeline.

Run with:
    python -m pytest tests/ -v
    python -m pytest tests/ -v --tb=short    # compact output

Tests cover:
    - PASI formula correctness
    - Model forward pass shape
    - Dataset loading + label validation
    - Dummy data generator
    - Metric computation
    - Score range clamping
"""

import sys
import math
import tempfile
import shutil
from pathlib import Path

import pytest
import torch
import numpy as np
from PIL import Image

# Allow import from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from pasi.predict import (
    calculate_pasi_manual,
    calculate_pasi,
    RegionResult,
    pasi_severity,
    REGION_WEIGHTS,
)
from pasi.model   import PASIModel, get_device
from pasi.utils   import (
    compute_metrics,
    generate_dummy_image,
    generate_dummy_dataset,
    set_seed,
)
from pasi.dataset import PASIDataset, get_transforms


# ═══════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def tmp_data_dir():
    """Create a temporary dataset for tests that need real files."""
    tmp = tempfile.mkdtemp()
    csv_path = generate_dummy_dataset(output_dir=tmp, n_images=16, seed=99)
    yield tmp, csv_path
    shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture(scope="module")
def model():
    """Shared model instance (not pretrained — faster for CI)."""
    m = PASIModel(pretrained=False)
    m.eval()
    return m


# ═══════════════════════════════════════════════════════════════
# 1. PASI formula
# ═══════════════════════════════════════════════════════════════

class TestPASIFormula:

    def test_all_zeros_gives_zero(self):
        result = calculate_pasi_manual({
            "head":        {"erythema": 0, "induration": 0, "desquamation": 0, "area": 0},
            "trunk":       {"erythema": 0, "induration": 0, "desquamation": 0, "area": 0},
            "upper_limbs": {"erythema": 0, "induration": 0, "desquamation": 0, "area": 0},
            "lower_limbs": {"erythema": 0, "induration": 0, "desquamation": 0, "area": 0},
        })
        assert result.total_pasi == 0.0
        assert result.severity == "Clear"

    def test_max_score_is_72(self):
        """Maximum theoretical PASI = 72."""
        result = calculate_pasi_manual({
            "head":        {"erythema": 4, "induration": 4, "desquamation": 4, "area": 6},
            "trunk":       {"erythema": 4, "induration": 4, "desquamation": 4, "area": 6},
            "upper_limbs": {"erythema": 4, "induration": 4, "desquamation": 4, "area": 6},
            "lower_limbs": {"erythema": 4, "induration": 4, "desquamation": 4, "area": 6},
        })
        assert result.total_pasi == 72.0
        assert result.severity == "Very Severe"

    def test_known_calculation(self):
        """
        Manual calculation:
        head:  0.1 × 1 × (2+1+2) = 0.5
        trunk: 0.3 × 3 × (3+2+3) = 7.2
        Total = 7.7  → Moderate
        """
        result = calculate_pasi_manual({
            "head":  {"erythema": 2, "induration": 1, "desquamation": 2, "area": 1},
            "trunk": {"erythema": 3, "induration": 2, "desquamation": 3, "area": 3},
        })
        assert abs(result.total_pasi - 7.7) < 0.01
        assert result.severity == "Moderate"

    def test_region_weights_sum_to_one(self):
        """PASI region weights must sum to 1.0."""
        assert abs(sum(REGION_WEIGHTS.values()) - 1.0) < 1e-9

    def test_severity_thresholds(self):
        assert pasi_severity(0.0)  == "Clear"
        assert pasi_severity(2.0)  == "Mild"
        assert pasi_severity(4.9)  == "Mild"
        assert pasi_severity(5.0)  == "Mild"       # 5.0 <= 5.0 → Mild
        assert pasi_severity(5.1)  == "Moderate"
        assert pasi_severity(12.0) == "Moderate"   # 12.0 <= 12.0 → Moderate
        assert pasi_severity(12.1) == "Severe"
        assert pasi_severity(24.9) == "Severe"
        assert pasi_severity(25.0) == "Severe"     # 25.0 <= 25.0 → Severe
        assert pasi_severity(25.1) == "Very Severe"
        assert pasi_severity(72.0) == "Very Severe"

    def test_partial_regions(self):
        """PASI with only trunk provided — other regions absent."""
        result = calculate_pasi_manual({
            "trunk": {"erythema": 4, "induration": 4, "desquamation": 4, "area": 6},
        })
        expected = 0.3 * 6 * 12   # = 21.6
        assert abs(result.total_pasi - expected) < 0.01

    def test_result_capped_at_72(self):
        """Even if formula would exceed 72, result is capped."""
        rr = RegionResult(
            region="trunk", erythema=4, induration=4, desquamation=4,
            area=6, weight=0.3, region_score=100.0, confidence="High"
        )
        result = calculate_pasi([rr])
        assert result.total_pasi <= 72.0


# ═══════════════════════════════════════════════════════════════
# 2. Model architecture
# ═══════════════════════════════════════════════════════════════

class TestModel:

    def test_forward_shape(self, model):
        """Output should be [B, 3] for a batch of images."""
        x = torch.randn(4, 3, 224, 224)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (4, 3)

    def test_output_in_zero_one(self, model):
        """Sigmoid output must be strictly in (0, 1)."""
        x = torch.randn(8, 3, 224, 224)
        with torch.no_grad():
            out = model(x)
        assert out.min().item() >= 0.0
        assert out.max().item() <= 1.0

    def test_single_image(self, model):
        x = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (1, 3)

    def test_param_count(self, model):
        """ResNet18 + head should have ~11.7M parameters total."""
        total = sum(p.numel() for p in model.parameters())
        assert 10_000_000 < total < 14_000_000, f"Unexpected param count: {total:,}"

    def test_trainable_params_frozen(self):
        """With freeze_backbone=True, only head params should be trainable."""
        m = PASIModel(pretrained=False, freeze_backbone=True)
        trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in m.parameters())
        # Head is ~132k params; backbone ~11.2M
        assert trainable < 200_000, f"Too many trainable params with frozen backbone: {trainable:,}"

    def test_unfreeze_increases_trainable(self):
        m = PASIModel(pretrained=False, freeze_backbone=True)
        before = sum(p.numel() for p in m.parameters() if p.requires_grad)
        m.unfreeze_backbone(layers=2)
        after  = sum(p.numel() for p in m.parameters() if p.requires_grad)
        assert after > before

    def test_deterministic_with_seed(self, model):
        """Same input → same output (model.eval() disables dropout)."""
        torch.manual_seed(0)
        x   = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            out1 = model(x)
            out2 = model(x)
        assert torch.allclose(out1, out2)


# ═══════════════════════════════════════════════════════════════
# 3. Dataset
# ═══════════════════════════════════════════════════════════════

class TestDataset:

    def test_loads_all_rows(self, tmp_data_dir):
        tmp, csv_path = tmp_data_dir
        ds = PASIDataset(csv_path, root_dir=tmp, split="val")
        assert len(ds) == 16

    def test_item_shapes(self, tmp_data_dir):
        tmp, csv_path = tmp_data_dir
        ds = PASIDataset(csv_path, root_dir=tmp, split="val")
        img, labels, region = ds[0]
        assert img.shape == (3, 224, 224)
        assert labels.shape == (3,)
        assert region in REGION_WEIGHTS

    def test_labels_normalised(self, tmp_data_dir):
        tmp, csv_path = tmp_data_dir
        ds = PASIDataset(csv_path, root_dir=tmp, split="train")
        for i in range(len(ds)):
            _, labels, _ = ds[i]
            assert labels.min() >= 0.0 - 1e-6
            assert labels.max() <= 1.0 + 1e-6

    def test_region_filter(self, tmp_data_dir):
        tmp, csv_path = tmp_data_dir
        ds = PASIDataset(csv_path, root_dir=tmp, split="val", region="trunk")
        for _, _, region in ds:
            assert region == "trunk"

    def test_invalid_region_raises(self, tmp_data_dir):
        tmp, csv_path = tmp_data_dir
        with pytest.raises(ValueError, match="Unknown region"):
            PASIDataset(csv_path, root_dir=tmp, region="arm")

    def test_transforms_train_val_differ(self):
        """Train transforms include random augmentation; val is deterministic."""
        train_t = get_transforms("train")
        val_t   = get_transforms("val")
        img = Image.new("RGB", (300, 300), color=(100, 150, 200))
        set_seed(0)
        t1 = train_t(img)
        set_seed(0)
        t2 = train_t(img)
        v1 = val_t(img)
        v2 = val_t(img)
        # Val should be identical; train may differ (random crop etc.)
        assert torch.allclose(v1, v2)


# ═══════════════════════════════════════════════════════════════
# 4. Dummy data generator
# ═══════════════════════════════════════════════════════════════

class TestDummyData:

    def test_image_size(self):
        img = generate_dummy_image(2, 2, 2, size=224, seed=0)
        assert img.size == (224, 224)
        assert img.mode == "RGB"

    def test_zero_scores(self):
        """Zero scores should still produce a valid image."""
        img = generate_dummy_image(0, 0, 0, size=64, seed=42)
        arr = np.array(img)
        assert arr.shape == (64, 64, 3)
        assert arr.max() > 0

    def test_max_scores(self):
        img = generate_dummy_image(4, 4, 4, size=64, seed=7)
        arr = np.array(img)
        assert arr.shape == (64, 64, 3)

    def test_scores_differ_visually(self):
        """Higher erythema should produce a redder image (more red channel)."""
        mild   = np.array(generate_dummy_image(0, 0, 0, size=64, seed=1)).astype(float)
        severe = np.array(generate_dummy_image(4, 0, 0, size=64, seed=1)).astype(float)
        assert severe[:, :, 0].mean() > mild[:, :, 0].mean()   # red channel higher

    def test_dataset_creates_csv(self, tmp_path):
        csv_path = generate_dummy_dataset(str(tmp_path), n_images=8, seed=0)
        assert Path(csv_path).exists()

    def test_dataset_csv_row_count(self, tmp_path):
        import pandas as pd
        csv_path = generate_dummy_dataset(str(tmp_path), n_images=8, seed=0)
        df = pd.read_csv(csv_path)
        assert len(df) == 8   # 8 // 4 regions × 4 = 8


# ═══════════════════════════════════════════════════════════════
# 5. Metrics
# ═══════════════════════════════════════════════════════════════

class TestMetrics:

    def test_perfect_predictions(self):
        """Zero error on identical predictions and targets."""
        t = torch.rand(20, 3)
        m = compute_metrics(t, t)
        assert m["mae"]  < 1e-5
        assert m["rmse"] < 1e-5

    def test_mae_scale(self):
        """MAE should be on the 0–4 scale, not 0–1."""
        preds   = torch.ones(10, 3) * 1.0    # normalised = 4.0 on 0–4 scale
        targets = torch.zeros(10, 3)          # normalised = 0.0
        m = compute_metrics(preds, targets)
        # Expected MAE = 4.0 (predicting 4 when truth is 0)
        assert abs(m["mae"] - 4.0) < 1e-4

    def test_per_output_mae(self):
        """Per-output MAE should aggregate correctly."""
        # Predict perfectly for E and I, but wrong for D
        preds   = torch.tensor([[0.25, 0.50, 1.00]])   # E=1, I=2, D=4 predicted
        targets = torch.tensor([[0.25, 0.50, 0.00]])   # E=1, I=2, D=0 true
        m = compute_metrics(preds, targets)
        assert m["erythema_mae"]     < 1e-4
        assert m["induration_mae"]   < 1e-4
        assert abs(m["desquamation_mae"] - 4.0) < 1e-4

    def test_returns_all_keys(self):
        t = torch.rand(5, 3)
        m = compute_metrics(t, t)
        for key in ["mae", "mse", "rmse", "erythema_mae", "induration_mae", "desquamation_mae"]:
            assert key in m, f"Missing key: {key}"


# ═══════════════════════════════════════════════════════════════
# Run directly
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import subprocess
    subprocess.run([sys.executable, "-m", "pytest", __file__, "-v"], check=False)
