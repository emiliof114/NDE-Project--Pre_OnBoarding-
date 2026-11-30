"""
Detect candidate defect boxes on a preprocessed radiograph.

Simple classical pipeline (baseline for POD):
  optional weld-ROI (border pattern) → threshold → connected components → boxes

Weld ROI idea:
  dark regions that touch the top or bottom image edge are treated as "outside";
  if that pattern is found confidently, detection runs only in the interior.
  If not found, fall back to the full image (no span reduction).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import scipy.ndimage as ndi

from src.loader import BoundingBox

Polarity = Literal["dark", "bright", "abs"]


def estimate_weld_interior_mask(
    image: np.ndarray,
    *,
    dark_percentile: float = 30.0,
    min_component_frac: float = 0.01,
    min_interior_frac: float = 0.15,
    max_interior_frac: float = 0.90,
    border_dilate: int = 10,
    interior_erode: int = 5,
    blur_sigma: float = 2.0,
    require_top_and_bottom: bool = True,
) -> np.ndarray | None:
    """
    Try to find outside/dark regions connected to the top and/or bottom edge.

    Returns
    -------
    interior mask (True = defect search allowed), or None if the border
    pattern is not detected confidently (caller should use full image).

    After excluding outside, the interior is eroded by ``interior_erode``
    pixels so detection stays away from the weld/space seam (where high-pass
    residuals often create long false-alarm ridges).
    """
    if image.ndim != 2:
        raise ValueError(f"image must be 2-D, got shape {image.shape}")

    h, w = image.shape
    smooth = ndi.gaussian_filter(image.astype(np.float64), sigma=blur_sigma)
    thr = float(np.percentile(smooth, dark_percentile))
    dark = smooth <= thr

    labeled, n_labels = ndi.label(dark)
    if n_labels == 0:
        return None

    top_labels = set(np.unique(labeled[0, :]).tolist()) - {0}
    bot_labels = set(np.unique(labeled[h - 1, :]).tolist()) - {0}
    border_labels = top_labels | bot_labels
    if not border_labels:
        return None

    counts = np.bincount(labeled.ravel(), minlength=n_labels + 1)
    min_area = max(1, int(min_component_frac * image.size))
    keep = {lab for lab in border_labels if int(counts[lab]) >= min_area}
    if not keep:
        return None

    touches_top = bool(keep & top_labels)
    touches_bot = bool(keep & bot_labels)
    if require_top_and_bottom and not (touches_top and touches_bot):
        # Pattern not sandwich-like → do not shrink span
        return None
    if not (touches_top or touches_bot):
        return None

    outside = np.isin(labeled, list(keep))
    if border_dilate > 0:
        outside = ndi.binary_dilation(outside, iterations=int(border_dilate))

    interior = ~outside
    if interior_erode > 0:
        interior = ndi.binary_erosion(
            interior, iterations=int(interior_erode)
        )

    frac = float(interior.mean())
    if frac < min_interior_frac or frac > max_interior_frac:
        return None

    # Interior should be a real searchable band, not dust
    interior_labeled, n_int = ndi.label(interior)
    if n_int == 0:
        return None
    int_counts = np.bincount(interior_labeled.ravel())
    largest = int(int_counts[1:].max()) if n_int >= 1 else 0
    if largest < min_interior_frac * image.size * 0.5:
        return None

    return interior


def threshold_mask(
    image: np.ndarray,
    threshold: float = 3.0,
    *,
    polarity: Polarity = "dark",
) -> np.ndarray:
    """
    Binary mask of candidate defect pixels.

    For normalize_robust output, threshold is in robust-sigma units.
    """
    if polarity == "dark":
        # Darker than local background → negative residual
        mask = image < -threshold
    elif polarity == "bright":
        mask = image > threshold
    elif polarity == "abs":
        mask = np.abs(image) > threshold
    else:
        raise ValueError(f"Unknown polarity: {polarity!r}")
    return mask.astype(bool)


def boxes_from_mask(
    mask: np.ndarray,
    *,
    min_area: float = 20.0,
) -> tuple[BoundingBox, ...]:
    """
    Label connected True regions and convert each to an axis-aligned box.

    min_area is in pixel^2 of the binary blob (not the box area).
    """
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {mask.shape}")

    labeled, n_labels = ndi.label(mask)
    if n_labels == 0:
        return ()

    boxes: list[BoundingBox] = []
    # ndi.find_objects returns a slice tuple per label (1..n), or None
    objects = ndi.find_objects(labeled)
    for label_idx, slc in enumerate(objects, start=1):
        if slc is None:
            continue
        y_slice, x_slice = slc
        component = labeled[slc] == label_idx
        area = int(component.sum())
        if area < min_area:
            continue

        # slices are half-open [start, stop); boxes use the same convention
        y1 = float(y_slice.start)
        y2 = float(y_slice.stop)
        x1 = float(x_slice.start)
        x2 = float(x_slice.stop)
        boxes.append(BoundingBox(x1=x1, x2=x2, y1=y1, y2=y2))

    return tuple(boxes)


def filter_boxes_near_roi_edge(
    boxes: tuple[BoundingBox, ...] | list[BoundingBox],
    interior_mask: np.ndarray,
    *,
    min_margin: float = 20.0,
) -> tuple[BoundingBox, ...]:
    """
    Drop boxes whose center is closer than ``min_margin`` px to the ROI edge.

    Distance is to the boundary of ``interior_mask`` (nearest False pixel),
    via Euclidean distance transform — not a fitted geometric weld line.
    """
    if min_margin <= 0 or not boxes:
        return tuple(boxes)

    interior = interior_mask.astype(bool)
    # d > 0 inside; d = 0 on/outside the mask boundary
    dist = ndi.distance_transform_edt(interior)
    h, w = interior.shape

    kept: list[BoundingBox] = []
    for box in boxes:
        cx, cy = box.center
        ix = int(np.clip(round(cx), 0, w - 1))
        iy = int(np.clip(round(cy), 0, h - 1))
        if float(dist[iy, ix]) >= min_margin:
            kept.append(box)
    return tuple(kept)


def detect_boxes(
    preprocessed: np.ndarray,
    *,
    threshold: float = 3.0,
    polarity: Polarity = "dark",
    min_area: float = 20.0,
    interior_mask: np.ndarray | None = None,
    roi_margin: float = 20.0,
) -> tuple[BoundingBox, ...]:
    """
    Run the baseline detector on a preprocessed image.

    If interior_mask is provided (from estimate_weld_interior_mask), candidate
    pixels outside that mask are ignored, and boxes within ``roi_margin``
    pixels of the ROI boundary are rejected. Pass None for full-image detection.
    """
    mask = threshold_mask(preprocessed, threshold, polarity=polarity)
    if interior_mask is not None:
        if interior_mask.shape != mask.shape:
            raise ValueError(
                f"interior_mask shape {interior_mask.shape} != image {mask.shape}"
            )
        mask = mask & interior_mask.astype(bool)
    boxes = boxes_from_mask(mask, min_area=min_area)
    if interior_mask is not None and roi_margin > 0:
        boxes = filter_boxes_near_roi_edge(
            boxes, interior_mask, min_margin=roi_margin
        )
    return boxes
