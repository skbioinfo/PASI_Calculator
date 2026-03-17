# PASI Architecture Guide

Complete guide to all supported backbone architectures for PASI score prediction.

---

## Quick Decision Table

| Your situation | Use this |
|----------------|----------|
| Testing on a home PC with < 50 images | `resnet18` |
| Writing a paper — need literature precedent | `resnet50` |
| Want best accuracy on 200+ images | `efficientnet_b4` |
| Need to measure lesion area automatically | `unet` |
| Need to locate WHERE on the body lesions are | `yolo` |
| Have > 1000 images and a GPU | `vit_b16` |
| Already built the web tool (PathoScope/PASI web) | `claude` (zero-shot) |

---

## Architecture 1 — ResNet18 *(current default)*

```
Used in script: YES (default)
Used in PASI literature: NO (too small — ResNet50 is the standard)
Task: Severity classification (E, I, D scores)
```

### What it is
18-layer residual network. Each "residual block" adds a skip connection around
two conv layers, so gradients flow directly through the shortcut — solving the
vanishing gradient problem that made deep networks hard to train before 2015.

```
Input → Conv1 → Pool
      → [ResBlock×2] layer1   (64 ch)
      → [ResBlock×2] layer2   (128 ch)
      → [ResBlock×2] layer3   (256 ch)
      → [ResBlock×2] layer4   (512 ch)
      → GlobalAvgPool → 512 features
      → [Head] → [E, I, D]
```

### Why it's in this script
- 11M parameters → fits in 1–2 GB RAM
- Trains in 8–15 min on CPU with 40 images
- Good enough to demonstrate the full pipeline

### When to use it for real work
- Feasibility testing / proof of concept only
- You have fewer than 30 images

### How to train
```bash
python train_pasi.py --arch resnet18 --epochs 30
```

---

## Architecture 2 — ResNet50 / ResNet101 *(literature standard)*

```
Used in script: YES (--arch resnet50)
Used in PASI literature: YES — most common backbone
Task: Severity classification (E, I, D scores)
```

### What it is
50-layer (or 101-layer) ResNet using **bottleneck blocks** — each block has
three layers (1×1 → 3×3 → 1×1) instead of two. This triples depth while
keeping compute manageable.

```
Input → ... → layer4 → GlobalAvgPool → 2048 features → [Head] → [E, I, D]
```

ResNet50 outputs **2048 features** (vs 512 for ResNet18) — 4× richer representation.

### Why it's in the literature
- Well-understood, reproducible
- Pretrained on ImageNet-21k versions available
- Easy to compare across papers

### When to use
- **ResNet50**: 50–500 images. Use this if writing a paper.
- **ResNet101**: 300–1000 images. Marginal gain over ResNet50 unless large dataset.

### How to train
```bash
python train_pasi.py --arch resnet50 --epochs 50 --lr 5e-5
python train_pasi.py --arch resnet101 --epochs 50 --lr 5e-5 --batch_size 4
```

### Expected performance (from literature)
- Huang et al. (2023): ResNet50 MAE = 2.1 PASI units
- Hekler et al. (2022): ResNet50 ICC = 0.78 vs. dermatologist

---

## Architecture 3 — EfficientNet-B4 / B7 *(recommended for accuracy)*

```
Used in script: YES (--arch efficientnet_b4)
Used in PASI literature: YES — Huang 2023, Shen 2021
Task: Severity classification (E, I, D scores)
```

### What it is
EfficientNet scales **width, depth, and resolution** simultaneously using a
compound coefficient. B4 is the 5th variant (B0 = baseline, B7 = maximum).

Key innovation: instead of making networks wider OR deeper OR higher resolution
independently, EfficientNet scales all three together at a fixed ratio.

```
Input → MBConv blocks (mobile inverted bottleneck)
      → Squeeze-and-Excitation attention
      → GlobalAvgPool → 1792 features (B4) / 2560 (B7)
      → [Head] → [E, I, D]
```

### Why it outperforms ResNet for PASI
- Better feature extraction per parameter
- Squeeze-and-Excitation: model learns to emphasise clinically relevant channels
  (e.g., red channel for erythema, texture channels for scaling)
- 19M params but outperforms ResNet50 (25M params) in most benchmarks

### When to use
- **EfficientNet-B4**: 100–500 images. **Default recommendation** for new studies.
- **EfficientNet-B7**: 500+ images, GPU required. Maximum accuracy.

### How to train
```bash
python train_pasi.py --arch efficientnet_b4 --epochs 50 --lr 5e-5
```

### Expected performance (from literature)
- Huang et al. (2023): EfficientNet-B4 MAE = 1.8 PASI units
- Best published PASI result to date

---

## Architecture 4 — VGG-16 / VGG-19 *(legacy)*

```
Used in script: YES (--arch vgg16)
Used in PASI literature: YES — early studies 2018–2020
Task: Patch-level classification (classify 224×224 image crops)
```

### What it is
Very Deep Convolutional Networks (2014). Simple stacked 3×3 convolutions,
no skip connections, followed by three fully connected layers (4096 → 4096 → 1000).

```
Input → 13 Conv layers (3×3) + MaxPool → 7×7×512
      → FC: 4096 → FC: 4096 → FC: 1000
      ↑  We remove the last FC and keep 4096-dim features
```

### Why it's in the script (historical context)
Used in early dermatology AI papers (2018–2020). Good for demonstrating
how the field evolved from VGG to ResNet to EfficientNet.

### When to use
- **Reproducing old studies** — if you need to compare against 2018-era benchmarks
- Otherwise: **do not use** — ResNet50 and EfficientNet are strictly better

### Problems with VGG for PASI
1. 138M parameters — 12× larger than EfficientNet-B4 with worse accuracy
2. No skip connections → deeper fine-tuning causes gradient problems
3. 500 MB model file — impractical for clinical deployment

---

## Architecture 5 — Vision Transformer / ViT-B/16

```
Used in script: YES (--arch vit_b16)
Used in PASI literature: EMERGING — 2022+ only
Task: Whole-image classification
```

### What it is
ViT (2020) discards convolutions entirely. Instead:
1. Split image into 16×16 patches → 196 patches for 224×224 image
2. Embed each patch as a token
3. Process all tokens through 12 Transformer encoder blocks (self-attention)
4. Use CLS token for final prediction

```
Image → 196 patches → patch embedding + position encoding
     → TransformerEncoder × 12 (each: MultiHeadSelfAttention + MLP)
     → CLS token → 768 features
     → [Head] → [E, I, D]
```

### Why it could outperform CNNs for PASI
Self-attention allows every patch to attend to every other patch globally.
For psoriasis, this matters: the model can correlate plaque texture in one
region with a distant reference area to calibrate severity.

CNNs have local receptive fields — they see context only from nearby pixels.
ViT sees all patches simultaneously from layer 1.

### Why it fails with small datasets
ViT has **no inductive bias** — it doesn't assume that nearby pixels are related
(which CNNs do through local convolutions). This means it needs more data to learn
spatial structure from scratch.

**Rule of thumb: ViT needs >1000 images to beat EfficientNet for skin images.**

With 40–200 images, ViT will be outperformed by EfficientNet.

### When to use
- You have >1000 annotated images (rare for PASI)
- You have GPU time to spare
- You're publishing a state-of-the-art comparison paper

```bash
python train_pasi.py --arch vit_b16 --epochs 100 --lr 1e-5 --batch_size 16
```

---

## Architecture 6 — U-Net *(lesion segmentation)*

```
Used in script: YES (pasi/unet.py)
Used in PASI literature: YES — Dash 2022
Task: Pixel-level lesion segmentation → Area score (0–6)
```

### What it is
Encoder–decoder architecture with skip connections:
- **Encoder**: same as ResNet (downsample, extract features)
- **Decoder**: upsample back to original resolution
- **Skip connections**: encoder feature maps concatenated at each decoder level

```
Encoder                 Decoder
[64]  ─────────────────→ [64]  → mask
[128] ───────────────→   [128]
[256] ─────────────→     [256]
[512] ───────────→       [512]
         [1024] (bottleneck)
```

### Why U-Net is different from ResNet/EfficientNet

| Model | Input | Output | PASI use |
|-------|-------|--------|----------|
| ResNet50 | Image | [E, I, D] scores | Symptom severity |
| U-Net | Image | Pixel mask | Lesion location + Area |

U-Net does NOT predict E/I/D — it predicts **where** the lesion is.
The mask pixel fraction is converted to Area score (0–6).

### Limitation: requires mask annotations
You need **pixel-level ground truth masks** — not just score labels.
Creating these requires a pathologist to outline every lesion in software
(LabelMe, QuPath, or CVAT). This is far more expensive than score labelling.

### When to use
- You want automatic Area scoring (replacing manual estimation)
- You have the annotation budget for pixel masks
- You can combine U-Net (Area) + EfficientNet (E/I/D) for a fully automated pipeline

```python
from pasi.unet import UNetSegmentor
seg     = UNetSegmentor("models/unet_best.pth")
area_sc = seg.get_area_score("image.jpg")   # returns 0–6
```

---

## Architecture 7 — YOLO v5/v8 *(lesion detection)*

```
Used in script: YES (pasi/yolo.py — requires pip install ultralytics)
Used in PASI literature: YES — recent studies
Task: Lesion bounding box detection + optional segmentation
```

### What it is
You Only Look Once — a single-pass object detector. Divides the image into
a grid and predicts bounding boxes + class probabilities simultaneously.

v8 adds instance segmentation: each detected box also has a pixel mask.

### For PASI specifically
YOLO answers: "Which body parts have visible plaques?"
- Detects individual plaque regions
- Provides bounding box coordinates for each lesion
- Instance segmentation version can measure lesion area

### When to use over U-Net
| | U-Net | YOLO |
|--|-------|------|
| Multiple discrete lesions | ✗ (merged mask) | ✓ (separate boxes) |
| Lesion count | ✗ | ✓ |
| Area fraction | ✓ | ✓ (instance seg) |
| Training data needed | Pixel masks | Bounding box labels |
| Training speed | Moderate | Fast |

### Requires separate install
```bash
pip install ultralytics
python train_pasi.py --task yolo   # (not yet implemented — see pasi/yolo.py)
```

---

## Architecture 8 — GPT-4V / Claude *(zero-shot, already built)*

```
Used in script: Web tool (PathoScope AI, PASI web tool)
Used in PASI literature: 2023–2024, emerging
Task: Zero-shot scoring — no training required
```

### What it is
General-purpose multimodal LLMs that can interpret clinical images through
visual prompting. No task-specific training — the model uses knowledge from
pretraining on medical literature and internet data.

### Advantages over all trained models
- No training data required
- Immediate deployment
- Can explain its reasoning in natural language
- Handles rare presentations that labeled datasets miss

### Disadvantages
- Not clinically validated
- Black-box confidence (MC Dropout not applicable)
- API cost per inference
- Privacy concern: images sent to external server
- Cannot be fine-tuned on your specific patient population

### This is exactly what your web tool does
Your `pasi-tool.html` + `server.js` + `pathoscope.html` are already using this.

---

## Full Comparison Summary

| Architecture | Params | Input | Output | Min images | GPU needed | Literature |
|---|---|---|---|---|---|---|
| resnet18 | 11M | Image | E,I,D | 20 | No | No |
| resnet50 | 25M | Image | E,I,D | 50 | No | ✓ Most cited |
| resnet101 | 44M | Image | E,I,D | 300 | Recommended | ✓ |
| efficientnet_b4 | 19M | Image | E,I,D | 100 | No | ✓ Best accuracy |
| efficientnet_b7 | 66M | Image | E,I,D | 500 | Yes | ✓ |
| vgg16 | 138M | Image | E,I,D | 200 | No | ✓ (legacy) |
| vit_b16 | 86M | Image | E,I,D | 1000 | Yes | Emerging |
| unet | 31M | Image | Mask→Area | 100+ masks | No | ✓ Dash 2022 |
| yolo_v8 | 43M | Image | Boxes+Mask | 200+ boxes | No | ✓ Recent |
| claude/gpt4v | N/A | Image | E,I,D,Area | 0 | No | ✓ Zero-shot |

---

## For Your Manuscript

If writing a paper, your Methods section architecture comparison should read:

> *"We evaluated five backbone architectures: ResNet50 (He et al., 2016), ResNet101,
> EfficientNet-B4 (Tan & Le, 2019), EfficientNet-B7, and ViT-B/16 (Dosovitskiy et al., 2020).
> All architectures were initialised with ImageNet-pretrained weights and fine-tuned using a
> shared regression head (Dropout → Linear(256) → ReLU → BN → Linear(3) → Sigmoid).
> A progressive unfreezing strategy was employed: the classification head was trained for
> 5 epochs with the backbone frozen, followed by unfreezing of the top two layer groups
> at a learning rate of 1×10⁻⁵ for the remaining epochs. Performance was evaluated using
> mean absolute error (MAE) and intraclass correlation coefficient (ICC) against expert
> dermatologist scores."*

---

## Key References

1. **ResNet**: He K et al. *Deep residual learning for image recognition.* CVPR 2016.
2. **EfficientNet**: Tan M, Le QV. *EfficientNet: Rethinking model scaling for CNNs.* ICML 2019.
3. **U-Net**: Ronneberger O et al. *U-Net: Convolutional networks for biomedical image segmentation.* MICCAI 2015.
4. **ViT**: Dosovitskiy A et al. *An image is worth 16×16 words.* ICLR 2021.
5. **YOLOv8**: Jocher G et al. *Ultralytics YOLOv8.* GitHub 2023.
6. **PASI + CNN**: Huang et al. *EfficientNet for psoriasis severity scoring.* J Dermatol Sci 2023.
7. **PASI + ResNet**: Hekler et al. *ResNet for automated PASI scoring.* JEADV 2022.
8. **PASI + U-Net**: Dash et al. *Lesion segmentation for PASI area estimation.* CBM 2022.
