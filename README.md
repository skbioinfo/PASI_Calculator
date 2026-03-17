# PASI Score Predictor — Local Deep Learning Tool

A fully local, PyTorch-based tool for predicting **Psoriasis Area and Severity Index (PASI)** scores from clinical photographs using a fine-tuned ResNet18 backbone. No cloud API required — runs entirely on your own machine.

---

## What This Tool Does

Predicts the three symptom scores **per body region** directly from images:
- **Erythema (E)** — redness, 0–4
- **Induration (I)** — thickness / plaque elevation, 0–4
- **Desquamation (D)** — scaling, 0–4

Then applies the official **PASI formula** (Fredriksson & Pettersson, 1978):

```
PASI = 0.1 × (E+I+D) × A_head
     + 0.2 × (E+I+D) × A_upper_limbs
     + 0.3 × (E+I+D) × A_trunk
     + 0.4 × (E+I+D) × A_lower_limbs

Max PASI = 72
```

---

## Architecture

```
Input image (224×224 RGB)
        │
   ResNet18 backbone  (ImageNet pretrained, 11M params)
        │  512-dim features
   Regression head
   Dropout(0.4) → Linear(512→256) → ReLU → BN → Dropout(0.3) → Linear(256→3) → Sigmoid
        │
   [E_norm, I_norm, D_norm]  ∈ (0,1)   →  × 4 → round  →  [E, I, D] ∈ {0…4}
        │
   PASI formula  →  Total score + severity category
```

---

## Project Structure

```
pasi-local/
├── pasi/
│   ├── __init__.py
│   ├── dataset.py          # Dataset, augmentation pipeline, DataLoader builder
│   ├── model.py            # ResNet18 + regression head, device auto-detection
│   ├── train.py            # Training loop, early stopping, LR scheduling
│   ├── predict.py          # MC-Dropout inference, PASI formula
│   └── utils.py            # Metrics, plots, dummy data generator
├── data/
│   ├── raw/{head,trunk,upper_limbs,lower_limbs}/
│   └── annotations/labels.csv
├── models/                 # Saved checkpoints
├── results/                # Plots and history CSV
├── tests/
│   └── test_pipeline.py    # pytest unit tests
├── generate_dummy_data.py
├── train_pasi.py
├── predict_pasi.py
└── requirements.txt
```

---

## Quick Start

```bash
# 1. Install
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Generate 40 synthetic labelled training images
python generate_dummy_data.py --n_images 40

# 3. Train
python train_pasi.py --epochs 30

# 4. Predict
python predict_pasi.py --image data/raw/trunk/img_0005.jpg --region trunk --area 3

# 5. Test formula only (no images)
python predict_pasi.py --manual

# 6. Run tests
python -m pytest tests/ -v
```

---

## Label Format (`data/annotations/labels.csv`)

```csv
image_path,region,erythema,induration,desquamation,area
data/raw/head/img_0001.jpg,head,2,1,2,1
data/raw/trunk/img_0005.jpg,trunk,3,2,3,3
```

---

## PASI Scoring Reference

### Symptom scores (E / I / D) — 0–4
| 0=None | 1=Slight | 2=Moderate | 3=Severe | 4=Very severe |

### Area (A) — 0–6
| 0=0% | 1=<10% | 2=10–30% | 3=30–50% | 4=50–70% | 5=70–90% | 6=>90% |

### Total PASI severity (≤ boundaries)
| ≤0=Clear | ≤5=Mild | ≤12=Moderate | ≤25=Severe | >25=Very Severe |

---

## Hardware

| Device | ~Time (40 imgs, 30 epochs) |
|--------|---------------------------|
| CPU | 8–15 min |
| CUDA GPU | 1–2 min |
| Apple MPS | 2–4 min |

Auto-detected. No configuration needed.

---

## Confidence Estimation (Monte Carlo Dropout)

Runs 10 forward passes with dropout active; std deviation across passes = confidence:

| Std | Label |
|-----|-------|
| < 0.05 | High |
| 0.05–0.12 | Moderate |
| > 0.12 | Low |

---

## Upgrading the Backbone

One-line change in `pasi/model.py`:

```python
# Default (fast, 11M params)
backbone = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1); in_features = 512

# Better accuracy (25M params)
backbone = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1); in_features = 2048

# Best accuracy/speed (EfficientNet-B4)
backbone = efficientnet_b4(weights=EfficientNet_B4_Weights.IMAGENET1K_V1); in_features = 1792
```

---

## ⚠ Disclaimer

**Research and educational use only.** Not clinically validated. Not approved for diagnosis or treatment decisions. All predictions must be reviewed by a qualified dermatologist.

---

## Citation

> Fredriksson T, Pettersson U. *Severe psoriasis — oral therapy with a new retinoid.*
> Dermatologica. 1978;157(4):238-244. (Original PASI formula)
# PASI_Calculator
# PASI_Calculator
