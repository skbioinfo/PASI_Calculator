"""
pasi/yolo.py
============
YOLO v8 wrapper for psoriasis lesion detection and localisation.

Purpose in the PASI pipeline:
    YOLO detects WHERE lesions are on the body image, then crops
    each detected region → feeds crops into PASIModel for E/I/D scoring.

    This two-stage pipeline mirrors clinical practice:
        1. Identify lesion locations (YOLO)
        2. Score each lesion (ResNet/EfficientNet regression head)

Two-stage pipeline:
    Full body image
         │
    YOLO v8 → bounding boxes [x1,y1,x2,y2, confidence, class]
         │
    Crop each box → resize to 224×224
         │
    PASIModel → E, I, D per crop
         │
    Average scores per body region
         │
    PASI formula

Installation:
    pip install ultralytics

Label format for YOLO training (YOLO v8 format):
    One .txt file per image, same name as image:
        <class_id> <x_center> <y_center> <width> <height>  (normalised 0–1)

    Classes:
        0 = psoriasis_plaque
        1 = erythema_only
        2 = scaling_only

Reference:
    Jocher G, et al. Ultralytics YOLOv8. 2023.
    https://github.com/ultralytics/ultralytics
"""

from pathlib import Path
from typing import List, Optional, Tuple

import torch
import numpy as np
from PIL import Image


# ─────────────────────────────────────────────────────────────
# Detection result dataclass
# ─────────────────────────────────────────────────────────────

class Detection:
    """Single YOLO detection result."""
    def __init__(
        self,
        x1: float, y1: float, x2: float, y2: float,
        confidence: float,
        class_id: int,
        class_name: str,
    ):
        self.x1         = x1
        self.y1         = y1
        self.x2         = x2
        self.y2         = y2
        self.confidence = confidence
        self.class_id   = class_id
        self.class_name = class_name

    @property
    def area_fraction(self) -> float:
        """Fraction of image area covered by this box (unnormalised — need image dims)."""
        return (self.x2 - self.x1) * (self.y2 - self.y1)

    def crop(self, image: Image.Image) -> Image.Image:
        """Crop this detection box from a PIL image."""
        return image.crop((int(self.x1), int(self.y1), int(self.x2), int(self.y2)))

    def __repr__(self):
        return (f"Detection(class={self.class_name}, conf={self.confidence:.2f}, "
                f"box=[{self.x1:.0f},{self.y1:.0f},{self.x2:.0f},{self.y2:.0f}])")


# ─────────────────────────────────────────────────────────────
# YOLO wrapper
# ─────────────────────────────────────────────────────────────

class PASIDetector:
    """
    YOLO v8 wrapper for psoriasis lesion detection.

    Requires:  pip install ultralytics

    Args:
        model_path  : Path to trained YOLO weights (.pt file)
                      Use "yolov8n.pt" to start with nano pretrained weights.
        conf_thresh : Minimum confidence to keep a detection
        iou_thresh  : NMS IoU threshold
        device      : "cuda", "cpu", or "mps"

    Example:
        >>> detector = PASIDetector("models/yolo_pasi.pt")
        >>> detections = detector.detect("data/raw/trunk/img_001.jpg")
        >>> for det in detections:
        ...     print(det)
    """

    CLASS_NAMES = {
        0: "psoriasis_plaque",
        1: "erythema_only",
        2: "scaling_only",
    }

    def __init__(
        self,
        model_path:  str   = "yolov8n.pt",
        conf_thresh: float = 0.25,
        iou_thresh:  float = 0.45,
        device:      str   = "cpu",
    ):
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError(
                "ultralytics is required for YOLO detection.\n"
                "Install with:  pip install ultralytics"
            )

        self.model       = YOLO(model_path)
        self.conf_thresh = conf_thresh
        self.iou_thresh  = iou_thresh
        self.device      = device

    def detect(
        self,
        image_path: str,
        verbose:    bool = False,
    ) -> List[Detection]:
        """
        Run YOLO detection on an image.

        Args:
            image_path : Path to input image
            verbose    : Print detection results

        Returns:
            List of Detection objects, sorted by confidence descending
        """
        results = self.model.predict(
            source  = image_path,
            conf    = self.conf_thresh,
            iou     = self.iou_thresh,
            device  = self.device,
            verbose = verbose,
        )

        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf     = float(box.conf[0])
                class_id = int(box.cls[0])
                detections.append(Detection(
                    x1=x1, y1=y1, x2=x2, y2=y2,
                    confidence=conf,
                    class_id=class_id,
                    class_name=self.CLASS_NAMES.get(class_id, f"class_{class_id}"),
                ))

        return sorted(detections, key=lambda d: d.confidence, reverse=True)

    def detect_and_crop(
        self,
        image_path: str,
        min_area:   int = 20 * 20,   # ignore tiny boxes < 20×20 px
    ) -> List[Tuple[Detection, Image.Image]]:
        """
        Detect lesions and return (detection, cropped_image) pairs.
        Crops are ready to feed into PASIModel for E/I/D scoring.

        Args:
            image_path : Path to input image
            min_area   : Minimum box area in pixels to keep

        Returns:
            List of (Detection, PIL.Image) tuples
        """
        image = Image.open(image_path).convert("RGB")
        dets  = self.detect(image_path)

        results = []
        for det in dets:
            box_area = (det.x2 - det.x1) * (det.y2 - det.y1)
            if box_area >= min_area:
                crop = det.crop(image)
                results.append((det, crop))
        return results

    def compute_area_score(
        self,
        image_path: str,
    ) -> int:
        """
        Estimate PASI area score from total detected lesion coverage.

        Merges all detection boxes, computes fraction of image covered,
        and maps to PASI 0–6 scale.

        Args:
            image_path : Path to image

        Returns:
            PASI area score 0–6
        """
        from .unet import fraction_to_pasi_area

        image = Image.open(image_path).convert("RGB")
        W, H  = image.size
        total_px = W * H

        dets = self.detect(image_path)
        if not dets:
            return 0

        # Create a coverage mask and fill all detected boxes
        coverage = np.zeros((H, W), dtype=bool)
        for det in dets:
            x1, y1 = max(0, int(det.x1)), max(0, int(det.y1))
            x2, y2 = min(W, int(det.x2)), min(H, int(det.y2))
            coverage[y1:y2, x1:x2] = True

        fraction = coverage.sum() / total_px
        return fraction_to_pasi_area(fraction)


# ─────────────────────────────────────────────────────────────
# YOLO training configuration generator
# ─────────────────────────────────────────────────────────────

YOLO_DATA_YAML_TEMPLATE = """
# YOLO v8 dataset configuration for PASI lesion detection
# Place this file at: data/yolo/dataset.yaml

path: {data_root}    # Root of dataset
train: images/train  # Relative to path
val:   images/val

nc: 3                # Number of classes
names:
  0: psoriasis_plaque
  1: erythema_only
  2: scaling_only

# Label format (per image .txt file):
# <class_id> <x_center> <y_center> <width> <height>  (normalised 0–1)
"""


def generate_yolo_config(data_root: str, output_path: str = "data/yolo/dataset.yaml") -> None:
    """
    Write a YOLO dataset.yaml configuration file.

    Args:
        data_root   : Absolute or relative path to your YOLO dataset root
        output_path : Where to write the config file
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(YOLO_DATA_YAML_TEMPLATE.format(data_root=data_root))
    print(f"[YOLO] Config written → {output_path}")
    print("[YOLO] Train with:")
    print(f"       yolo detect train data={output_path} model=yolov8n.pt epochs=50 imgsz=640")


# ─────────────────────────────────────────────────────────────
# ViT-specific notes (not a separate file, documented here)
# ─────────────────────────────────────────────────────────────
"""
Vision Transformer (ViT) Notes
==============================

ViT is already supported in model.py via arch="vit_b16".
Key differences from CNN backbones:

1. Patch embedding: divides 224×224 image into 16×16 patches (196 patches)
   Each patch is linearly embedded to a 768-dim vector.

2. No spatial inductive bias: unlike CNNs, ViT does not assume
   adjacent pixels are related. This is why it needs more data.

3. Attention maps: ViT's self-attention can be visualised to show
   which image regions the model focuses on — useful for clinical
   explainability (similar to GradCAM for CNNs).

When to use ViT for PASI:
    - You have > 1000 labelled images
    - You want explainable attention maps
    - You have a GPU (ViT is slow on CPU)

When NOT to use ViT:
    - Small dataset (< 500 images) → EfficientNet-B4 will outperform it
    - CPU-only environment → too slow

Fine-tuning ViT tip:
    Use a very small learning rate (1e-5 to 5e-5) for the transformer
    blocks and a higher rate (1e-4) for the regression head.
    The unfreeze_backbone(layers=N) method in model.py handles this.
"""
