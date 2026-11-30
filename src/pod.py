"""
Probability of Detection (POD) vs defect size.

Introductory version: bin GT defects by equivalent diameter and compute
hit rate per bin. Also supports a simple logistic curve fit when enough
data are available.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.loader import BoundingBox
from src.score import ScoreResult


@dataclass(frozen=True)
class DefectOutcome:
    """One GT defect with size and whether it was detected (hit)."""

    image_id: int
    equivalent_diameter: float
    area: float
    detected: bool


def outcomes_from_score(
    image_id: int,
    gt_boxes: tuple[BoundingBox, ...] | list[BoundingBox],
    score: ScoreResult,
) -> tuple[DefectOutcome, ...]:
    """Build per-GT hit/miss rows from a ScoreResult."""
    hit_set = set(score.hit_gt_indices)
    rows: list[DefectOutcome] = []
    for i, box in enumerate(gt_boxes):
        rows.append(
            DefectOutcome(
                image_id=image_id,
                equivalent_diameter=box.equivalent_diameter,
                area=box.area,
                detected=i in hit_set,
            )
        )
    return tuple(rows)


@dataclass(frozen=True)
class PodBin:
    size_min: float
    size_max: float
    size_center: float
    n: int
    n_hits: int

    @property
    def pod(self) -> float:
        return float(self.n_hits / self.n) if self.n else 0.0


def bin_pod(
    outcomes: tuple[DefectOutcome, ...] | list[DefectOutcome],
    *,
    n_bins: int = 8,
    min_per_bin: int = 5,
) -> tuple[PodBin, ...]:
    """
    Equal-count (quantile) bins on equivalent diameter when possible;
    fall back to linear bins if needed.
    """
    if not outcomes:
        return ()

    sizes = np.asarray([o.equivalent_diameter for o in outcomes], dtype=np.float64)
    hits = np.asarray([1 if o.detected else 0 for o in outcomes], dtype=np.int32)

    n_bins = max(1, min(n_bins, max(1, len(outcomes) // max(1, min_per_bin))))
    # Quantile edges
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(sizes, qs))
    if edges.size < 2:
        edges = np.asarray([float(sizes.min()), float(sizes.max()) + 1e-6])

    bins: list[PodBin] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        # last bin inclusive on the right
        if hi == edges[-1]:
            sel = (sizes >= lo) & (sizes <= hi)
        else:
            sel = (sizes >= lo) & (sizes < hi)
        n = int(sel.sum())
        if n == 0:
            continue
        n_hits = int(hits[sel].sum())
        bins.append(
            PodBin(
                size_min=float(lo),
                size_max=float(hi),
                size_center=float(0.5 * (lo + hi)),
                n=n,
                n_hits=n_hits,
            )
        )
    return tuple(bins)


def fit_logistic_pod(
    outcomes: tuple[DefectOutcome, ...] | list[DefectOutcome],
) -> dict[str, float | np.ndarray] | None:
    """
    Fit P(detect | log(size)) with logistic regression.

    Returns None if statsmodels is unavailable or fit fails / too few classes.
    """
    if len(outcomes) < 10:
        return None
    y = np.asarray([1 if o.detected else 0 for o in outcomes], dtype=np.float64)
    if y.min() == y.max():
        return None
    x = np.log(
        np.asarray([max(o.equivalent_diameter, 1e-6) for o in outcomes], dtype=np.float64)
    )

    try:
        import statsmodels.api as sm
    except ImportError:
        return None

    X = sm.add_constant(x)
    try:
        model = sm.Logit(y, X).fit(disp=False)
    except Exception:
        return None

    grid = np.linspace(float(x.min()), float(x.max()), 100)
    Xg = sm.add_constant(grid)
    pod = model.predict(Xg)
    return {
        "log_size_grid": grid,
        "size_grid": np.exp(grid),
        "pod_grid": np.asarray(pod, dtype=np.float64),
        "intercept": float(model.params[0]),
        "slope": float(model.params[1]),
    }


def plot_pod_curve(
    outcomes: tuple[DefectOutcome, ...] | list[DefectOutcome],
    out_path: Path,
    *,
    n_bins: int = 8,
    title: str = "POD vs equivalent diameter",
) -> Path:
    """Save binned POD (+ optional logistic curve) figure."""
    out_path = Path(out_path)
    bins = bin_pod(outcomes, n_bins=n_bins)
    fit = fit_logistic_pod(outcomes)

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)

    if bins:
        centers = [b.size_center for b in bins]
        pods = [b.pod for b in bins]
        ns = [b.n for b in bins]
        ax.errorbar(
            centers,
            pods,
            fmt="o",
            color="C0",
            capsize=3,
            label="binned POD",
        )
        for c, p, n in zip(centers, pods, ns):
            ax.annotate(f"n={n}", (c, p), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)

    if fit is not None:
        ax.plot(
            fit["size_grid"],
            fit["pod_grid"],
            color="C1",
            label="logistic fit (log size)",
        )

    sizes = [o.equivalent_diameter for o in outcomes]
    hits = [1 if o.detected else 0 for o in outcomes]
    ax.scatter(
        sizes,
        hits,
        alpha=0.15,
        s=12,
        c="gray",
        label="GT hit=1 / miss=0",
        zorder=0,
    )

    ax.set_xlabel("Equivalent diameter (px)")
    ax.set_ylabel("POD")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(f"{title}  (N={len(outcomes)} GT defects)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
