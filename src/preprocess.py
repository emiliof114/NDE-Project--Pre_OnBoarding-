"""
Preprocess radiographs so defects stand out as local contrast.

Pipeline idea:
  flatten background (large blur subtraction)
  → light denoise
  → optional robust normalize (for a stable detect threshold later)
"""

from __future__ import annotations

import numpy as np
import scipy.ndimage as ndi


def flatten_background(image: np.ndarray, sigma: float = 25.0) -> np.ndarray:
    """Subtract a large Gaussian blur to remove slow weld/background shading."""
    blurred = ndi.gaussian_filter(image, sigma=sigma)
    return image - blurred


def denoise(image: np.ndarray, size: int = 3) -> np.ndarray:
    """Light median filter to reduce speckles without erasing small defects."""
    if size < 1:
        raise ValueError(f"denoise size must be >= 1, got {size}")
    return ndi.median_filter(image, size=size)


def normalize_robust(image: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Center by median and scale by MAD (≈ robust std).

    Makes later thresholds less dependent on absolute residual amplitude.
    """
    med = float(np.median(image))
    mad = float(np.median(np.abs(image - med)))
    scale = 1.4826 * mad + eps  # 1.4826 ≈ std for Gaussian noise via MAD
    return (image - med) / scale


def preprocess(
    image: np.ndarray,
    *,
    flatten_sigma: float = 25.0,
    denoise_size: int = 3,
    normalize: bool = True,
) -> np.ndarray:
    """Full preprocess chain used by Detect."""
    out = flatten_background(image, sigma=flatten_sigma)
    out = denoise(out, size=denoise_size)
    if normalize:
        out = normalize_robust(out)
    return out
