"""
Explore GDXray Welds ground-truth defect geometry.

Purpose: lock in a POD-friendly size metric (equivalent diameter) and
characterize the labeled defect population before preprocess/detect/score.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.loader import (
    DEFAULT_DATA_ROOT,
    BoundingBox,
    list_image_ids,
    load_ground_truth,
)


@dataclass(frozen=True)
class DefectRecord:
    """One GT defect with geometry used for exploration / POD sizing."""

    image_id: int
    box: BoundingBox

    @property
    def width(self) -> float:
        return self.box.width

    @property
    def height(self) -> float:
        return self.box.height

    @property
    def area(self) -> float:
        return self.box.area

    @property
    def equivalent_diameter(self) -> float:
        return self.box.equivalent_diameter


def collect_defects(
    series: str = "W0001",
    data_root: Path | str = DEFAULT_DATA_ROOT,
) -> tuple[DefectRecord, ...]:
    """Flatten all GT boxes in a series into DefectRecord rows."""
    data_root = Path(data_root)
    series_dir = data_root / series
    if not series_dir.is_dir():
        raise FileNotFoundError(
            f"Series folder not found: {series_dir}\n"
            f"Expected GDXray Welds under {data_root}"
        )
    gt = load_ground_truth(series_dir / "ground_truth.txt")
    ids = list_image_ids(series_dir, series)

    records: list[DefectRecord] = []
    for image_id in ids:
        for box in gt.get(image_id, []):
            records.append(DefectRecord(image_id=image_id, box=box))
    return tuple(records)


def geometry_arrays(
    records: tuple[DefectRecord, ...] | list[DefectRecord],
) -> dict[str, np.ndarray]:
    """Stack geometry fields into float64 arrays (empty-safe)."""
    if not records:
        empty = np.asarray([], dtype=np.float64)
        return {
            "image_id": np.asarray([], dtype=np.int64),
            "width": empty,
            "height": empty,
            "area": empty,
            "equivalent_diameter": np.asarray([], dtype=np.float64),
        }
    return {
        "image_id": np.asarray([r.image_id for r in records], dtype=np.int64),
        "width": np.asarray([r.width for r in records], dtype=np.float64),
        "height": np.asarray([r.height for r in records], dtype=np.float64),
        "area": np.asarray([r.area for r in records], dtype=np.float64),
        "equivalent_diameter": np.asarray(
            [r.equivalent_diameter for r in records], dtype=np.float64
        ),
    }


def _minmax_median(arr: np.ndarray) -> dict[str, float | None]:
    if arr.size == 0:
        return {"min": None, "median": None, "max": None}
    return {
        "min": float(arr.min()),
        "median": float(np.median(arr)),
        "max": float(arr.max()),
    }


def summarize_defects(
    records: tuple[DefectRecord, ...] | list[DefectRecord],
    *,
    series: str = "W0001",
) -> dict:
    """Inventory + size stats for the explore step (and console report)."""
    geom = geometry_arrays(records)
    image_ids = sorted({int(i) for i in geom["image_id"]}) if geom["image_id"].size else []
    # Include images that appear only via caller context? Prefer counting from records.
    defects_per_image = {
        int(i): int(np.sum(geom["image_id"] == i)) for i in image_ids
    }
    return {
        "series": series,
        "n_defects": int(len(records)),
        "n_images_with_defects": len(image_ids),
        "defects_per_image": defects_per_image,
        "width_px": _minmax_median(geom["width"]),
        "height_px": _minmax_median(geom["height"]),
        "area_px2": _minmax_median(geom["area"]),
        "equiv_diameter_px": _minmax_median(geom["equivalent_diameter"]),
    }


def plot_size_distributions(
    records: tuple[DefectRecord, ...] | list[DefectRecord],
    out_path: Path,
    *,
    series: str = "W0001",
    show: bool = False,
) -> Path:
    """
    Save a 2x2 figure: area, equivalent diameter, width, height histograms.

    Equivalent diameter is highlighted as the planned POD size axis.
    """
    out_path = Path(out_path)
    geom = geometry_arrays(records)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    panels = [
        (axes[0, 0], geom["area"], "Area (px²)", "C0"),
        (axes[0, 1], geom["equivalent_diameter"], "Equivalent diameter (px)  [POD size]", "C1"),
        (axes[1, 0], geom["width"], "Width (px)", "C2"),
        (axes[1, 1], geom["height"], "Height (px)", "C3"),
    ]
    for ax, data, label, color in panels:
        if data.size == 0:
            ax.text(0.5, 0.5, "no defects", ha="center", va="center", transform=ax.transAxes)
        else:
            ax.hist(data, bins=40, color=color, edgecolor="white", linewidth=0.4)
        ax.set_xlabel(label)
        ax.set_ylabel("Count")

    fig.suptitle(
        f"{series} GT defect sizes  (n={len(records)})",
        fontsize=12,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return out_path


def plot_defects_per_image(
    records: tuple[DefectRecord, ...] | list[DefectRecord],
    out_path: Path,
    *,
    series: str = "W0001",
    all_image_ids: list[int] | None = None,
    show: bool = False,
) -> Path:
    """Bar chart of labeled defect count per radiograph."""
    out_path = Path(out_path)
    geom = geometry_arrays(records)
    if all_image_ids is None:
        ids = sorted({int(i) for i in geom["image_id"]}) if geom["image_id"].size else []
    else:
        ids = list(all_image_ids)
    counts = [
        int(np.sum(geom["image_id"] == i)) if geom["image_id"].size else 0 for i in ids
    ]

    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    ax.bar([str(i) for i in ids], counts, color="steelblue", edgecolor="white")
    ax.set_xlabel("Image id")
    ax.set_ylabel("GT defect count")
    ax.set_title(f"{series} defects per image  (total={len(records)})")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return out_path
