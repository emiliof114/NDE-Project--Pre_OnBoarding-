"""
Preview radiograph preprocess: raw vs flattened residual vs full chain.

Usage (from project root):
    python scripts/preprocess_preview.py
    python scripts/preprocess_preview.py --image-ids 1 2 5
    python scripts/preprocess_preview.py --show
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.loader import DEFAULT_DATA_ROOT, load_weld_sample  # noqa: E402
from src.preprocess import flatten_background, preprocess  # noqa: E402


def _downsample(image: np.ndarray, max_display_width: int = 1600) -> np.ndarray:
    """Nearest-neighbor shrink for wide panoramas (display only)."""
    h, w = image.shape
    if w <= max_display_width:
        return image
    scale = max_display_width / w
    new_w = max_display_width
    new_h = max(1, int(round(h * scale)))
    ys = (np.arange(new_h) / scale).astype(int).clip(0, h - 1)
    xs = (np.arange(new_w) / scale).astype(int).clip(0, w - 1)
    return image[ys][:, xs]


def _symmetric_vmax(image: np.ndarray) -> float:
    v = float(np.max(np.abs(image)))
    return v if v > 0 else 1.0


def save_preprocess_preview(
    sample,
    out_path: Path,
    *,
    flatten_sigma: float = 25.0,
    denoise_size: int = 3,
    show: bool = False,
) -> None:
    """Save 3-panel figure: raw | flatten only | full preprocess."""
    raw = sample.image
    flat = flatten_background(raw, sigma=flatten_sigma)
    full = preprocess(
        raw,
        flatten_sigma=flatten_sigma,
        denoise_size=denoise_size,
        normalize=True,
    )

    raw_d = _downsample(raw)
    flat_d = _downsample(flat)
    full_d = _downsample(full)

    fig, axes = plt.subplots(
        3, 1, figsize=(12, 7.5), constrained_layout=True, squeeze=False
    )

    axes[0, 0].imshow(raw_d, cmap="gray", vmin=0.0, vmax=1.0)
    axes[0, 0].set_title(
        f"{sample.series} image {sample.image_id:04d}  |  raw  |  {raw.shape[1]}×{raw.shape[0]} px"
    )
    axes[0, 0].set_axis_off()

    v_flat = _symmetric_vmax(flat_d)
    axes[1, 0].imshow(flat_d, cmap="gray", vmin=-v_flat, vmax=v_flat)
    axes[1, 0].set_title(
        f"flatten_background (sigma={flatten_sigma})  |  "
        f"min={flat.min():.3f}  max={flat.max():.3f}"
    )
    axes[1, 0].set_axis_off()

    v_full = _symmetric_vmax(full_d)
    axes[2, 0].imshow(full_d, cmap="gray", vmin=-v_full, vmax=v_full)
    axes[2, 0].set_title(
        f"preprocess (flatten → denoise size={denoise_size} → normalize)  |  "
        f"min={full.min():.3f}  max={full.max():.3f}"
    )
    axes[2, 0].set_axis_off()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"Wrote {out_path}")
    print(
        f"  flat:  shape={flat.shape}  min={flat.min():.4f}  max={flat.max():.4f}"
    )
    print(
        f"  full:  shape={full.shape}  min={full.min():.4f}  max={full.max():.4f}"
    )
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Path to data/Welds",
    )
    parser.add_argument(
        "--image-ids",
        type=int,
        nargs="+",
        default=[1],
        help="1-based image ids (default: 1)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "preprocess",
        help="Directory for saved figures",
    )
    parser.add_argument("--flatten-sigma", type=float, default=25.0)
    parser.add_argument("--denoise-size", type=int, default=3)
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open interactive matplotlib windows",
    )
    args = parser.parse_args()

    for image_id in args.image_ids:
        sample = load_weld_sample(
            image_id, data_root=args.data_root, load_mask=False
        )
        out = args.out_dir / f"{sample.series}_{sample.image_id:04d}_preprocess.png"
        save_preprocess_preview(
            sample,
            out,
            flatten_sigma=args.flatten_sigma,
            denoise_size=args.denoise_size,
            show=args.show,
        )


if __name__ == "__main__":
    main()
