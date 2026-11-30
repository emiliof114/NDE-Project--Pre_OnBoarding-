"""
Sanity-check GDXray Welds ground-truth boxes by overlaying them on radiographs.

Usage (from project root):
    python scripts/visualize_gt.py
    python scripts/visualize_gt.py --image-ids 1 2 5
    python scripts/visualize_gt.py --show   # also open interactive windows

NDE note: before scoring POD we must trust the labels. Drawing every GT box on
the raw radiograph (and optionally the W0002 mask) catches coordinate-order
mistakes (x1/x2 vs y1/y2) and off-by-one image indexing early.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

# Allow `python scripts/visualize_gt.py` without installing the package
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.loader import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    BoundingBox,
    iter_weld_samples,
    summarize_series,
)


def draw_boxes(
    ax: plt.Axes,
    boxes: tuple[BoundingBox, ...] | list[BoundingBox],
    *,
    edgecolor: str = "lime",
    linewidth: float = 1.0,
) -> None:
    for box in boxes:
        x1, y1, x2, y2 = box.as_xyxy()
        ax.add_patch(
            Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                edgecolor=edgecolor,
                linewidth=linewidth,
            )
        )


def visualize_sample(
    sample,
    out_path: Path,
    *,
    show: bool = False,
    max_display_width: int = 1600,
) -> None:
    """Save a figure: radiograph + GT boxes (+ mask panel if available)."""
    image = sample.image
    h, w = image.shape
    # Downsample wide panoramas for readable on-screen plots (boxes scaled too)
    scale = 1.0
    if w > max_display_width:
        scale = max_display_width / w
        new_w = max_display_width
        new_h = max(1, int(round(h * scale)))
        # nearest-neighbor via index map — no scipy dependency in viz path
        ys = (np.arange(new_h) / scale).astype(int).clip(0, h - 1)
        xs = (np.arange(new_w) / scale).astype(int).clip(0, w - 1)
        disp = image[ys][:, xs]
        scaled_boxes = [
            BoundingBox(b.x1 * scale, b.x2 * scale, b.y1 * scale, b.y2 * scale)
            for b in sample.boxes
        ]
        mask_disp = None
        if sample.mask is not None:
            mask_disp = sample.mask[ys][:, xs]
    else:
        disp = image
        scaled_boxes = list(sample.boxes)
        mask_disp = sample.mask

    n_panels = 2 if mask_disp is not None else 1
    fig, axes = plt.subplots(
        n_panels,
        1,
        figsize=(12, 3.2 * n_panels),
        squeeze=False,
        constrained_layout=True,
    )

    ax0 = axes[0, 0]
    ax0.imshow(disp, cmap="gray", vmin=0.0, vmax=1.0)
    draw_boxes(ax0, scaled_boxes)
    ax0.set_title(
        f"{sample.series} image {sample.image_id:04d}  |  "
        f"{w}×{h} px  |  {len(sample.boxes)} GT boxes"
    )
    ax0.set_axis_off()

    if mask_disp is not None:
        ax1 = axes[1, 0]
        ax1.imshow(mask_disp, cmap="gray", vmin=0.0, vmax=1.0)
        draw_boxes(ax1, scaled_boxes, edgecolor="cyan")
        ax1.set_title("W0002 ideal segmentation (GT boxes overlaid)")
        ax1.set_axis_off()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"Wrote {out_path}  ({len(sample.boxes)} boxes)")
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Path to data/Welds (default: <project>/data/Welds)",
    )
    parser.add_argument(
        "--image-ids",
        type=int,
        nargs="+",
        default=None,
        help="Subset of 1-based image ids (default: all in W0001)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "gt_overlays",
        help="Directory for saved figures",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open interactive matplotlib windows",
    )
    parser.add_argument(
        "--no-mask",
        action="store_true",
        help="Skip loading W0002 masks",
    )
    args = parser.parse_args()

    summary = summarize_series(series="W0001", data_root=args.data_root)
    print("=== W0001 inventory ===")
    print(f"  images:  {summary['n_images']}")
    print(f"  defects: {summary['n_defects']}")
    print(f"  per image: {summary['defects_per_image']}")
    print(f"  area [px^2] min/med/max: {summary['area_px2']}")
    print(f"  equiv. diameter [px] min/med/max: {summary['equiv_diameter_px']}")
    print()

    for sample in iter_weld_samples(
        series="W0001",
        data_root=args.data_root,
        load_mask=not args.no_mask,
        image_ids=args.image_ids,
    ):
        out = args.out_dir / f"W0001_{sample.image_id:04d}_gt.png"
        visualize_sample(sample, out, show=args.show)


if __name__ == "__main__":
    main()
