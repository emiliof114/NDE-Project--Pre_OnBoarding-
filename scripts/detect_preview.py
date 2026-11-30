"""
Preview baseline defect detections vs ground-truth boxes.

Default: full-image detection (general baseline).
Optional: --weld-roi enables experimental border-based span reduction.

Usage (from project root):
    python scripts/detect_preview.py
    python scripts/detect_preview.py --image-ids 1 2 5
    python scripts/detect_preview.py --weld-roi
    python scripts/detect_preview.py --threshold 3 --min-area 20
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detect import (  # noqa: E402
    Polarity,
    detect_boxes,
    estimate_weld_interior_mask,
)
from src.loader import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    BoundingBox,
    load_weld_sample,
)
from src.preprocess import preprocess  # noqa: E402


def draw_boxes(
    ax: plt.Axes,
    boxes: tuple[BoundingBox, ...] | list[BoundingBox],
    *,
    edgecolor: str,
    linewidth: float = 1.0,
    label: str | None = None,
) -> None:
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box.as_xyxy()
        ax.add_patch(
            Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                edgecolor=edgecolor,
                linewidth=linewidth,
                label=label if i == 0 else None,
            )
        )


def _downsample_with_mask(
    image: np.ndarray,
    boxes_a: tuple[BoundingBox, ...],
    boxes_b: tuple[BoundingBox, ...],
    mask: np.ndarray | None = None,
    max_display_width: int = 1600,
) -> tuple[np.ndarray, list[BoundingBox], list[BoundingBox], np.ndarray | None]:
    h, w = image.shape
    if w <= max_display_width:
        return image, list(boxes_a), list(boxes_b), mask

    scale = max_display_width / w
    new_w = max_display_width
    new_h = max(1, int(round(h * scale)))
    ys = (np.arange(new_h) / scale).astype(int).clip(0, h - 1)
    xs = (np.arange(new_w) / scale).astype(int).clip(0, w - 1)
    disp = image[ys][:, xs]
    mask_d = mask[ys][:, xs] if mask is not None else None

    def scale_boxes(boxes: tuple[BoundingBox, ...]) -> list[BoundingBox]:
        return [
            BoundingBox(b.x1 * scale, b.x2 * scale, b.y1 * scale, b.y2 * scale)
            for b in boxes
        ]

    return disp, scale_boxes(boxes_a), scale_boxes(boxes_b), mask_d


def save_detect_preview(
    sample,
    out_path: Path,
    *,
    threshold: float = 3.0,
    polarity: Polarity = "dark",
    min_area: float = 20.0,
    use_weld_roi: bool = False,
    roi_margin: float = 10.0,
    show: bool = False,
) -> tuple[BoundingBox, ...]:
    proc = preprocess(sample.image)

    interior = None
    roi_note = "ROI=full image (fallback)"
    if use_weld_roi:
        interior = estimate_weld_interior_mask(sample.image)
        if interior is not None:
            roi_note = (
                f"ROI=weld interior ({100.0 * interior.mean():.1f}% of pixels), "
                f"edge_margin={roi_margin:g}px"
            )
        else:
            roi_note = "ROI=full image (border pattern not found)"

    dets = detect_boxes(
        proc,
        threshold=threshold,
        polarity=polarity,
        min_area=min_area,
        interior_mask=interior,
        roi_margin=roi_margin if interior is not None else 0.0,
    )

    disp, gt_boxes, det_boxes, interior_d = _downsample_with_mask(
        sample.image, sample.boxes, dets, mask=interior
    )
    proc_disp, _, det_on_proc, _ = _downsample_with_mask(proc, (), dets)

    fig, axes = plt.subplots(
        2, 1, figsize=(12, 6.5), constrained_layout=True, squeeze=False
    )

    ax0 = axes[0, 0]
    ax0.imshow(disp, cmap="gray", vmin=0.0, vmax=1.0)
    if interior_d is not None:
        # Dim outside-ROI so the kept span is obvious
        overlay = np.zeros((*interior_d.shape, 4), dtype=np.float64)
        overlay[~interior_d] = (1.0, 0.2, 0.2, 0.35)
        ax0.imshow(overlay)
    draw_boxes(ax0, gt_boxes, edgecolor="lime", label=f"GT ({len(sample.boxes)})")
    draw_boxes(ax0, det_boxes, edgecolor="magenta", label=f"Det ({len(dets)})")
    ax0.legend(loc="upper right", fontsize=8, framealpha=0.7)
    ax0.set_title(
        f"{sample.series} image {sample.image_id:04d}  |  "
        f"raw + GT (lime) + detections (magenta)  |  {roi_note}"
    )
    ax0.set_axis_off()

    ax1 = axes[1, 0]
    v = float(np.max(np.abs(proc_disp))) or 1.0
    ax1.imshow(proc_disp, cmap="gray", vmin=-v, vmax=v)
    draw_boxes(ax1, det_on_proc, edgecolor="cyan")
    ax1.set_title(
        f"preprocessed  |  thr={threshold} polarity={polarity} min_area={min_area}"
    )
    ax1.set_axis_off()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(
        f"Wrote {out_path}  (GT={len(sample.boxes)}, det={len(dets)}, {roi_note})"
    )
    if show:
        plt.show()
    plt.close(fig)
    return dets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--image-ids", type=int, nargs="+", default=[1, 2, 3, 5]
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "detect",
    )
    parser.add_argument("--threshold", type=float, default=3.0)
    parser.add_argument(
        "--polarity",
        choices=["dark", "bright", "abs"],
        default="dark",
    )
    parser.add_argument("--min-area", type=float, default=20.0)
    parser.add_argument(
        "--weld-roi",
        action="store_true",
        help="Enable experimental weld-border ROI (off by default)",
    )
    parser.add_argument(
        "--roi-margin",
        type=float,
        default=10.0,
        help="With --weld-roi: reject dets whose center is within this many px of ROI edge",
    )
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    for image_id in args.image_ids:
        sample = load_weld_sample(
            image_id, data_root=args.data_root, load_mask=False
        )
        out = args.out_dir / f"{sample.series}_{sample.image_id:04d}_detect.png"
        save_detect_preview(
            sample,
            out,
            threshold=args.threshold,
            polarity=args.polarity,
            min_area=args.min_area,
            use_weld_roi=args.weld_roi,
            roi_margin=args.roi_margin,
            show=args.show,
        )


if __name__ == "__main__":
    main()
