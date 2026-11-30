"""
Preprocessing Module — Three-Stage Image Enhancement for Medical Packaging
As described in Section 2.2 and Supplementary Table S1:
  1. Contrast Limited Adaptive Histogram Equalization (CLAHE) on L-channel (LAB space)
     - clipLimit = 2.0, tileGridSize = (8, 8)
  2. Bilateral Filtering
     - d = 9, sigmaColor = 75, sigmaSpace = 75
  3. Unsharp Masking
     - Gaussian blur kernel with weight = 1.5
"""

import cv2
import numpy as np


def apply_clahe(img_bgr, clip_limit=2.0, tile_grid_size=(8, 8)):
    """Apply CLAHE on the lightness channel of LAB color space."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l)
    lab_enhanced = cv2.merge((l_enhanced, a, b))
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)


def apply_bilateral_filter(img_bgr, d=9, sigma_color=75, sigma_space=75):
    """Apply edge-preserving bilateral smoothing."""
    return cv2.bilateralFilter(img_bgr, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)


def apply_unsharp_mask(img_bgr, weight=1.5):
    """Apply unsharp masking to enhance character stroke edges."""
    gaussian = cv2.GaussianBlur(img_bgr, (0, 0), 2.0)
    unsharp = cv2.addWeighted(img_bgr, weight, gaussian, -(weight - 1.0), 0)
    return unsharp


def preprocess_image(img_bgr):
    """Execute complete three-stage pre-processing pipeline."""
    c1 = apply_clahe(img_bgr, clip_limit=2.0, tile_grid_size=(8, 8))
    c2 = apply_bilateral_filter(c1, d=9, sigma_color=75, sigma_space=75)
    c3 = apply_unsharp_mask(c2, weight=1.5)
    return c3
