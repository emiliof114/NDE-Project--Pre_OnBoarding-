"""
Explore GDXray Welds GT defect sizes (POD x-axis prep).

Usage (from project root):
    python scripts/explore_gt.py
    python scripts/explore_gt.py --show
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explore import (  # noqa: E402
    collect_defects,
    plot_defects_per_image,
    plot_size_distributions,
    summarize_defects,
)
from src.loader import DEFAULT_DATA_ROOT, list_image_ids  # noqa: E402


def _print_summary(summary: dict) -> None:
    print(f"=== {summary['series']} defect geometry ===")
    print(f"  defects: {summary['n_defects']}")
    print(f"  images with >=1 defect: {summary['n_images_with_defects']}")
    print(f"  per image: {summary['defects_per_image']}")
    print(f"  width  [px]     min/med/max: {summary['width_px']}")
    print(f"  height [px]     min/med/max: {summary['height_px']}")
    print(f"  area   [px^2]   min/med/max: {summary['area_px2']}")
    print(f"  equiv. diameter [px] min/med/max: {summary['equiv_diameter_px']}")
    print()
    print("  POD size metric: equivalent_diameter = 2*sqrt(area/pi)")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Path to data/Welds (default: <project>/data/Welds)",
    )
    parser.add_argument(
        "--series",
        type=str,
        default="W0001",
        help="Series folder name (default: W0001)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "explore",
        help="Directory for saved figures",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open interactive matplotlib windows",
    )
    args = parser.parse_args()

    records = collect_defects(series=args.series, data_root=args.data_root)
    summary = summarize_defects(records, series=args.series)
    _print_summary(summary)

    series_dir = args.data_root / args.series
    all_ids = list_image_ids(series_dir, args.series)

    size_path = args.out_dir / f"{args.series}_size_histograms.png"
    count_path = args.out_dir / f"{args.series}_defects_per_image.png"

    plot_size_distributions(
        records, size_path, series=args.series, show=args.show
    )
    plot_defects_per_image(
        records,
        count_path,
        series=args.series,
        all_image_ids=all_ids,
        show=args.show,
    )
    print(f"Wrote {size_path}")
    print(f"Wrote {count_path}")


if __name__ == "__main__":
    main()
