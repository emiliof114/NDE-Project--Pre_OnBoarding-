"""
Score detections against ground-truth boxes via IoU matching.

A GT box is a hit if matched to a detection with IoU >= threshold.
Unmatched GT → miss; unmatched detections → false alarms.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.loader import BoundingBox


def box_iou(a: BoundingBox, b: BoundingBox) -> float:
    """Intersection-over-union of two axis-aligned boxes."""
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = a.area + b.area - inter
    if union <= 0.0:
        return 0.0
    return float(inter / union)


@dataclass(frozen=True)
class Match:
    gt_index: int
    det_index: int
    iou: float


@dataclass(frozen=True)
class ScoreResult:
    """Per-image (or aggregated) detection scoring summary."""

    n_gt: int
    n_det: int
    n_hits: int
    n_misses: int
    n_false_alarms: int
    matches: tuple[Match, ...]
    hit_gt_indices: tuple[int, ...]
    miss_gt_indices: tuple[int, ...]
    false_alarm_det_indices: tuple[int, ...]

    @property
    def recall(self) -> float:
        return float(self.n_hits / self.n_gt) if self.n_gt else 0.0

    @property
    def precision(self) -> float:
        return float(self.n_hits / self.n_det) if self.n_det else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return float(2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0


def match_boxes(
    gt_boxes: tuple[BoundingBox, ...] | list[BoundingBox],
    det_boxes: tuple[BoundingBox, ...] | list[BoundingBox],
    *,
    iou_threshold: float = 0.3,
) -> ScoreResult:
    """
    Greedy one-to-one matching: repeatedly take the highest-IoU pair
    above ``iou_threshold`` until none remain.
    """
    gt_boxes = list(gt_boxes)
    det_boxes = list(det_boxes)
    n_gt, n_det = len(gt_boxes), len(det_boxes)

    if n_gt == 0 and n_det == 0:
        return ScoreResult(0, 0, 0, 0, 0, (), (), (), ())

    iou_mat = np.zeros((n_gt, n_det), dtype=np.float64)
    for i, g in enumerate(gt_boxes):
        for j, d in enumerate(det_boxes):
            iou_mat[i, j] = box_iou(g, d)

    matched_gt: set[int] = set()
    matched_det: set[int] = set()
    matches: list[Match] = []

    while True:
        best_iou = -1.0
        best_i = best_j = -1
        for i in range(n_gt):
            if i in matched_gt:
                continue
            for j in range(n_det):
                if j in matched_det:
                    continue
                v = float(iou_mat[i, j])
                if v > best_iou:
                    best_iou = v
                    best_i, best_j = i, j
        if best_iou < iou_threshold or best_i < 0:
            break
        matched_gt.add(best_i)
        matched_det.add(best_j)
        matches.append(Match(best_i, best_j, best_iou))

    hit_gt = tuple(sorted(matched_gt))
    miss_gt = tuple(i for i in range(n_gt) if i not in matched_gt)
    fa_det = tuple(j for j in range(n_det) if j not in matched_det)

    return ScoreResult(
        n_gt=n_gt,
        n_det=n_det,
        n_hits=len(matches),
        n_misses=len(miss_gt),
        n_false_alarms=len(fa_det),
        matches=tuple(matches),
        hit_gt_indices=hit_gt,
        miss_gt_indices=miss_gt,
        false_alarm_det_indices=fa_det,
    )


def aggregate_scores(scores: list[ScoreResult]) -> dict[str, float | int]:
    """Sum counts across images; recompute precision/recall."""
    n_gt = sum(s.n_gt for s in scores)
    n_det = sum(s.n_det for s in scores)
    n_hits = sum(s.n_hits for s in scores)
    n_misses = sum(s.n_misses for s in scores)
    n_fa = sum(s.n_false_alarms for s in scores)
    precision = float(n_hits / n_det) if n_det else 0.0
    recall = float(n_hits / n_gt) if n_gt else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "n_images": len(scores),
        "n_gt": n_gt,
        "n_det": n_det,
        "n_hits": n_hits,
        "n_misses": n_misses,
        "n_false_alarms": n_fa,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
