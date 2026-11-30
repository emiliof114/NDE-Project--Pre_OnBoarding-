"""
Run Phase 1 end-to-end: load → preprocess → detect → score → POD.

Usage (from project root):
    python scripts/run_phase1.py
    python scripts/run_phase1.py --threshold 3 --iou 0.3
    python scripts/run_phase1.py --weld-roi
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detect import (  # noqa: E402
    detect_boxes,
    estimate_weld_interior_mask,
)
from src.loader import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    BoundingBox,
    iter_weld_samples,
    list_image_ids,
)
from src.pod import (  # noqa: E402
    bin_pod,
    outcomes_from_score,
    plot_pod_curve,
)
from src.preprocess import preprocess  # noqa: E402
from src.score import aggregate_scores, match_boxes  # noqa: E402


def draw_boxes(ax, boxes, *, edgecolor: str, linewidth: float = 1.0) -> None:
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


def _downsample(
    image: np.ndarray,
    *box_lists: tuple[BoundingBox, ...],
    max_display_width: int = 1600,
):
    h, w = image.shape
    if w <= max_display_width:
        return image, [list(b) for b in box_lists]
    scale = max_display_width / w
    new_w = max_display_width
    new_h = max(1, int(round(h * scale)))
    ys = (np.arange(new_h) / scale).astype(int).clip(0, h - 1)
    xs = (np.arange(new_w) / scale).astype(int).clip(0, w - 1)
    disp = image[ys][:, xs]
    scaled = []
    for boxes in box_lists:
        scaled.append(
            [
                BoundingBox(b.x1 * scale, b.x2 * scale, b.y1 * scale, b.y2 * scale)
                for b in boxes
            ]
        )
    return disp, scaled


def save_score_overlay(
    sample,
    dets: tuple[BoundingBox, ...],
    score,
    out_path: Path,
) -> None:
    hit_gt = [sample.boxes[i] for i in score.hit_gt_indices]
    miss_gt = [sample.boxes[i] for i in score.miss_gt_indices]
    fa_det = [dets[j] for j in score.false_alarm_det_indices]
    hit_det = [dets[m.det_index] for m in score.matches]

    disp, (hit_gt_d, miss_gt_d, hit_det_d, fa_det_d) = _downsample(
        sample.image, tuple(hit_gt), tuple(miss_gt), tuple(hit_det), tuple(fa_det)
    )

    fig, ax = plt.subplots(figsize=(12, 3.2), constrained_layout=True)
    ax.imshow(disp, cmap="gray", vmin=0.0, vmax=1.0)
    draw_boxes(ax, hit_gt_d, edgecolor="lime")
    draw_boxes(ax, miss_gt_d, edgecolor="yellow")
    draw_boxes(ax, hit_det_d, edgecolor="cyan")
    draw_boxes(ax, fa_det_d, edgecolor="magenta")
    ax.set_title(
        f"{sample.series} {sample.image_id:04d}  |  "
        f"hits={score.n_hits} misses={score.n_misses} FA={score.n_false_alarms}  |  "
        f"P={score.precision:.2f} R={score.recall:.2f}  |  "
        f"lime=hit GT, yellow=miss GT, cyan=hit det, magenta=FA"
    )
    ax.set_axis_off()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--series", type=str, default="W0001")
    parser.add_argument(
        "--image-ids",
        type=int,
        nargs="+",
        default=None,
        help="Subset of ids (default: all in series)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "phase1",
    )
    parser.add_argument("--threshold", type=float, default=3.0)
    parser.add_argument("--min-area", type=float, default=20.0)
    parser.add_argument("--iou", type=float, default=0.3, help="IoU match threshold")
    parser.add_argument(
        "--weld-roi",
        action="store_true",
        help="Optional experimental weld-border ROI",
    )
    parser.add_argument("--roi-margin", type=float, default=10.0)
    parser.add_argument("--pod-bins", type=int, default=8)
    args = parser.parse_args()

    series_dir = args.data_root / args.series
    ids = (
        args.image_ids
        if args.image_ids is not None
        else list_image_ids(series_dir, args.series)
    )

    out_dir = args.out_dir
    overlay_dir = out_dir / "score_overlays"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_scores = []
    all_outcomes = []
    per_image = []

    print(f"=== Phase 1: {args.series}  thr={args.threshold} IoU>={args.iou} ===")
    for sample in iter_weld_samples(
        series=args.series,
        data_root=args.data_root,
        load_mask=False,
        image_ids=ids,
    ):
        proc = preprocess(sample.image)
        interior = None
        if args.weld_roi:
            interior = estimate_weld_interior_mask(sample.image)

        dets = detect_boxes(
            proc,
            threshold=args.threshold,
            min_area=args.min_area,
            interior_mask=interior,
            roi_margin=args.roi_margin if interior is not None else 0.0,
        )
        score = match_boxes(sample.boxes, dets, iou_threshold=args.iou)
        all_scores.append(score)
        outcomes = outcomes_from_score(sample.image_id, sample.boxes, score)
        all_outcomes.extend(outcomes)

        row = {
            "image_id": sample.image_id,
            "n_gt": score.n_gt,
            "n_det": score.n_det,
            "n_hits": score.n_hits,
            "n_misses": score.n_misses,
            "n_false_alarms": score.n_false_alarms,
            "precision": score.precision,
            "recall": score.recall,
            "f1": score.f1,
        }
        per_image.append(row)
        print(
            f"  img {sample.image_id:04d}: GT={score.n_gt:3d} det={score.n_det:3d} "
            f"hit={score.n_hits:3d} miss={score.n_misses:3d} FA={score.n_false_alarms:3d} "
            f"P={score.precision:.2f} R={score.recall:.2f}"
        )

        save_score_overlay(
            sample,
            dets,
            score,
            overlay_dir / f"{sample.series}_{sample.image_id:04d}_score.png",
        )

    summary = aggregate_scores(all_scores)
    print()
    print("=== Aggregate ===")
    print(
        f"  images={summary['n_images']}  GT={summary['n_gt']}  det={summary['n_det']}"
    )
    print(
        f"  hits={summary['n_hits']}  misses={summary['n_misses']}  "
        f"FA={summary['n_false_alarms']}"
    )
    print(
        f"  precision={summary['precision']:.3f}  recall={summary['recall']:.3f}  "
        f"F1={summary['f1']:.3f}"
    )

    bins = bin_pod(all_outcomes, n_bins=args.pod_bins)
    print()
    print("=== POD bins (equiv. diameter) ===")
    for b in bins:
        print(
            f"  [{b.size_min:7.1f}, {b.size_max:7.1f}]  n={b.n:3d}  "
            f"hits={b.n_hits:3d}  POD={b.pod:.2f}"
        )

    pod_path = out_dir / f"{args.series}_pod_curve.png"
    plot_pod_curve(
        all_outcomes,
        pod_path,
        n_bins=args.pod_bins,
        title=f"{args.series} POD vs size (IoU>={args.iou}, thr={args.threshold})",
    )
    print(f"\nWrote {pod_path}")
    print(f"Wrote overlays under {overlay_dir}")

    metrics_path = out_dir / f"{args.series}_metrics.json"
    payload = {
        "series": args.series,
        "threshold": args.threshold,
        "min_area": args.min_area,
        "iou_threshold": args.iou,
        "weld_roi": args.weld_roi,
        "aggregate": summary,
        "per_image": per_image,
        "pod_bins": [
            {
                "size_min": b.size_min,
                "size_max": b.size_max,
                "size_center": b.size_center,
                "n": b.n,
                "n_hits": b.n_hits,
                "pod": b.pod,
            }
            for b in bins
        ],
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {metrics_path}")


if __name__ == "__main__":
    main()
