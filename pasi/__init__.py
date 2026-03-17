"""
PASI Score Predictor
====================
Local deep learning tool for estimating Psoriasis Area and Severity Index
scores from clinical photographs using ResNet18.

Modules:
    dataset  - PyTorch Dataset class and augmentation pipeline
    model    - ResNet18 backbone with multi-output regression head
    train    - Training and validation loop with early stopping
    predict  - Single-image inference and PASI formula
    utils    - Metrics, plotting helpers, dummy data generator
"""

__version__ = "1.0.0"
__author__  = "Research Use Only"
