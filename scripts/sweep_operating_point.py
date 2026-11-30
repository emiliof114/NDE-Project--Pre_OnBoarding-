"""Sweep detect threshold (+ optional ROI) and write comparison JSON."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detect import detect_boxes, estimate_weld_interior_mask  # noqa: E402
from src.loader import DEFAULT_DATA_ROOT, iter_weld_samples, list_image_ids  # noqa: E402
from src.pod import outcomes_from_score  # noqa: E402
from src.preprocess import preprocess  # noqa: E402
from src.score import aggregate_scores, match_boxes  # noqa: E402


def run(
    *,
    threshold: float,
    weld_roi: bool = False,
    iou: float = 0.3,
    min_area: float = 20.0,
) -> dict:
    root = Path(DEFAULT_DATA_ROOT)
    ids = list_image_ids(root / "W0001", "W0001")
    scores = []
    for sample in iter_weld_samples(
        series="W0001", data_root=root, load_mask=False, image_ids=ids
    ):
        proc = preprocess(sample.image)
        interior = estimate_weld_interior_mask(sample.image) if weld_roi else None
        dets = detect_boxes(
            proc,
            threshold=threshold,
            min_area=min_area,
            interior_mask=interior,
            roi_margin=10.0 if interior is not None else 0.0,
        )
        score = match_boxes(sample.boxes, dets, iou_threshold=iou)
        scores.append(score)
        _ = outcomes_from_score(sample.image_id, sample.boxes, score)
    return aggregate_scores(scores)


def main() -> None:
    sweep = []
    for thr in (2.0, 2.5, 3.0, 3.5, 4.0):
        agg = run(threshold=thr, weld_roi=False)
        row = {
            "mode": "full",
            "threshold": thr,
            "precision": agg["precision"],
            "recall": agg["recall"],
            "f1": agg["f1"],
            "n_hits": agg["n_hits"],
            "n_misses": agg["n_misses"],
            "n_false_alarms": agg["n_false_alarms"],
            "n_det": agg["n_det"],
            "n_gt": agg["n_gt"],
        }
        sweep.append(row)
        print(
            f"full thr={thr}: P={agg['precision']:.3f} R={agg['recall']:.3f} "
            f"F1={agg['f1']:.3f} FA={agg['n_false_alarms']} hits={agg['n_hits']}"
        )

    agg_roi = run(threshold=3.0, weld_roi=True)
    roi_row = {
        "mode": "weld_roi",
        "threshold": 3.0,
        "precision": agg_roi["precision"],
        "recall": agg_roi["recall"],
        "f1": agg_roi["f1"],
        "n_hits": agg_roi["n_hits"],
        "n_misses": agg_roi["n_misses"],
        "n_false_alarms": agg_roi["n_false_alarms"],
        "n_det": agg_roi["n_det"],
        "n_gt": agg_roi["n_gt"],
    }
    print(
        f"roi  thr=3.0: P={agg_roi['precision']:.3f} R={agg_roi['recall']:.3f} "
        f"F1={agg_roi['f1']:.3f} FA={agg_roi['n_false_alarms']} hits={agg_roi['n_hits']}"
    )

    # Prefer highest F1; tie-break on fewer FAs
    best = max(sweep, key=lambda r: (r["f1"], -r["n_false_alarms"]))
    out = {
        "iou_threshold": 0.3,
        "min_area": 20.0,
        "sweep_full": sweep,
        "weld_roi_thr3": roi_row,
        "recommended_operating_point": {
            "mode": best["mode"],
            "threshold": best["threshold"],
            "reason": "highest F1 on full-image sweep (IoU>=0.3)",
            "precision": best["precision"],
            "recall": best["recall"],
            "f1": best["f1"],
        },
    }
    out_path = PROJECT_ROOT / "results" / "phase1" / "operating_point_sweep.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    print(
        f"Recommended: thr={best['threshold']}  "
        f"P={best['precision']:.3f} R={best['recall']:.3f} F1={best['f1']:.3f}"
    )


if __name__ == "__main__":
    main()
