"""
GDXray Welds loader (Mery et al., J. Nondestructive Evaluation 34:42, 2015).

Ground-truth format (confirmed by inspecting the files, not assumed):
    each row:  image_id  x1  x2  y1  y2
    - image_id is 1-based index into the series (1 → *_0001.png, …)
    - boxes are axis-aligned with x1 < x2, y1 < y2 (pixel coords)
    - W0001 = radiographic images; W0002 = matching binary defect masks

License: research/education only — do not redistribute the data/.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image


# Default layout after extracting GDXray Welds into the project data/ folder
DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[1] / "data" / "Welds"


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned defect box in image pixel coordinates."""

    x1: float
    x2: float
    y1: float
    y2: float

    @property
    def width(self) -> float:
        return float(self.x2 - self.x1)

    @property
    def height(self) -> float:
        return float(self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def equivalent_diameter(self) -> float:
        """POD-friendly size proxy: diameter of a circle with the same area."""
        return float(2.0 * np.sqrt(self.area / np.pi))

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def as_xyxy(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    def as_int_xyxy(self) -> tuple[int, int, int, int]:
        """Pixel indices suitable for drawing (inclusive-ish clip left to caller)."""
        return (
            int(np.floor(self.x1)),
            int(np.floor(self.y1)),
            int(np.ceil(self.x2)),
            int(np.ceil(self.y2)),
        )


@dataclass(frozen=True)
class WeldSample:
    """One radiograph + its ground-truth boxes (+ optional binary mask)."""

    series: str
    image_id: int
    image_path: Path
    image: np.ndarray
    boxes: tuple[BoundingBox, ...]
    mask_path: Path | None = None
    mask: np.ndarray | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.image.shape[0]), int(self.image.shape[1]))


def _series_dir(data_root: Path, series: str) -> Path:
    path = data_root / series
    if not path.is_dir():
        raise FileNotFoundError(
            f"Series folder not found: {path}\n"
            f"Expected GDXray Welds under {data_root}"
        )
    return path


def _image_filename(series: str, image_id: int) -> str:
    return f"{series}_{image_id:04d}.png"


def load_ground_truth(gt_path: Path) -> dict[int, list[BoundingBox]]:
    """
    Parse a GDXray Welds ground_truth.txt file.

    Returns mapping: image_id (1-based int) → list of BoundingBox.
    """
    gt_path = Path(gt_path)
    if not gt_path.is_file():
        raise FileNotFoundError(f"Ground-truth file not found: {gt_path}")

    raw = np.loadtxt(gt_path)
    if raw.ndim == 1:
        raw = raw.reshape(1, -1)
    if raw.shape[1] != 5:
        raise ValueError(
            f"Unexpected ground-truth shape {raw.shape} in {gt_path}; "
            "expected 5 columns: image_id x1 x2 y1 y2"
        )

    by_image: dict[int, list[BoundingBox]] = {}
    for row in raw:
        image_id = int(round(row[0]))
        x1, x2, y1, y2 = map(float, row[1:5])
        if not (x1 <= x2 and y1 <= y2):
            raise ValueError(
                f"Invalid box for image {image_id}: x1={x1}, x2={x2}, y1={y1}, y2={y2}"
            )
        by_image.setdefault(image_id, []).append(BoundingBox(x1, x2, y1, y2))
    return by_image


def load_image(path: Path) -> np.ndarray:
    """Load a PNG as a 2-D float64 array in [0, 1] (grayscale)."""
    path = Path(path)
    with Image.open(path) as im:
        arr = np.asarray(im)
    if arr.ndim == 3:
        # Rare for this series, but keep loader robust
        arr = arr.mean(axis=2)
    arr = arr.astype(np.float64)
    # 1-bit masks come as 0/1; 8-bit radiographs as 0..255
    peak = arr.max()
    if peak > 1.0:
        arr = arr / 255.0
    return arr


def list_image_ids(series_dir: Path, series: str) -> list[int]:
    """Sorted 1-based image ids present as PNG files in a series folder."""
    ids: list[int] = []
    for path in sorted(series_dir.glob(f"{series}_*.png")):
        stem = path.stem  # e.g. W0001_0003
        try:
            ids.append(int(stem.split("_")[1]))
        except (IndexError, ValueError) as exc:
            raise ValueError(f"Unexpected image name: {path.name}") from exc
    if not ids:
        raise FileNotFoundError(f"No {series}_*.png images in {series_dir}")
    return ids


def load_weld_sample(
    image_id: int,
    *,
    series: str = "W0001",
    data_root: Path | str = DEFAULT_DATA_ROOT,
    load_mask: bool = True,
    mask_series: str = "W0002",
) -> WeldSample:
    """
    Load one radiograph and its ground-truth boxes.

    If load_mask=True, also load the corresponding W0002 binary mask when present.
    Ground truth is read from the radiograph series folder (W0001/ground_truth.txt).
    """
    data_root = Path(data_root)
    series_dir = _series_dir(data_root, series)
    gt = load_ground_truth(series_dir / "ground_truth.txt")

    image_path = series_dir / _image_filename(series, image_id)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = load_image(image_path)
    boxes = tuple(gt.get(image_id, []))

    mask_path: Path | None = None
    mask: np.ndarray | None = None
    if load_mask:
        mask_dir = data_root / mask_series
        candidate = mask_dir / _image_filename(mask_series, image_id)
        if candidate.is_file():
            mask_path = candidate
            mask = load_image(candidate)

    return WeldSample(
        series=series,
        image_id=image_id,
        image_path=image_path,
        image=image,
        boxes=boxes,
        mask_path=mask_path,
        mask=mask,
    )


def iter_weld_samples(
    *,
    series: str = "W0001",
    data_root: Path | str = DEFAULT_DATA_ROOT,
    load_mask: bool = True,
    image_ids: list[int] | None = None,
) -> Iterator[WeldSample]:
    """Yield WeldSample objects for each image in the series (or a subset)."""
    data_root = Path(data_root)
    series_dir = _series_dir(data_root, series)
    ids = image_ids if image_ids is not None else list_image_ids(series_dir, series)
    for image_id in ids:
        yield load_weld_sample(
            image_id,
            series=series,
            data_root=data_root,
            load_mask=load_mask,
        )


def summarize_series(
    series: str = "W0001",
    data_root: Path | str = DEFAULT_DATA_ROOT,
) -> dict:
    """Quick inventory: image count, defect count, size stats (for explore step)."""
    data_root = Path(data_root)
    series_dir = _series_dir(data_root, series)
    gt = load_ground_truth(series_dir / "ground_truth.txt")
    ids = list_image_ids(series_dir, series)

    areas = []
    diams = []
    for image_id in ids:
        for box in gt.get(image_id, []):
            areas.append(box.area)
            diams.append(box.equivalent_diameter)

    areas_arr = np.asarray(areas, dtype=np.float64)
    diams_arr = np.asarray(diams, dtype=np.float64)
    return {
        "series": series,
        "n_images": len(ids),
        "n_defects": int(areas_arr.size),
        "defects_per_image": {i: len(gt.get(i, [])) for i in ids},
        "area_px2": {
            "min": float(areas_arr.min()) if areas_arr.size else None,
            "median": float(np.median(areas_arr)) if areas_arr.size else None,
            "max": float(areas_arr.max()) if areas_arr.size else None,
        },
        "equiv_diameter_px": {
            "min": float(diams_arr.min()) if diams_arr.size else None,
            "median": float(np.median(diams_arr)) if diams_arr.size else None,
            "max": float(diams_arr.max()) if diams_arr.size else None,
        },
    }
