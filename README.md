# NDE Weld Radiograph Pipeline (Pre-Onboarding)

End-to-end practice project for nondestructive evaluation (NDE): load real weld X-ray images, trust and explore ground-truth labels, preprocess, detect defects, score against GT, and estimate Probability of Detection (POD) vs size.

Built as preparation for an NDE engineering internship context: emphasize inspection logic, label sanity checks, and honest limits of classical detection—not a black-box “AI demo.”

## Goals

1. **Inspect** GDXray Welds radiographs with known defect annotations  
2. **Detect** candidate defects with a transparent classical pipeline  
3. **Score** detections against ground truth (hits / misses / false alarms)  
4. **Quantify POD** vs defect size (equivalent diameter)

Phase 2 (separate): active thermography on controlled flat-bottom-hole panels.

## Dataset

[GDXray Welds](https://domingomery.ing.puc.cl/material/gdxray/) (Mery et al., *J. Nondestructive Evaluation*, 2015).

| Series | Content |
|--------|---------|
| **W0001** | Radiographic images (10 PNGs) |
| **W0002** | Matching binary “ideal” defect masks |
| **W0003 / W0004** | Related source material (not required for the baseline path) |

Ground-truth boxes live in `ground_truth.txt` as:

```text
image_id   x1   x2   y1   y2
```

- `image_id` is 1-based (`1` → `W0001_0001.png`)  
- Boxes are axis-aligned pixel coordinates  

**License:** research / education use only — **do not redistribute** the raw `data/` folder. This repo gitignores `data/` and `results/`.

Place the extracted Welds tree at:

```text
data/Welds/W0001/
data/Welds/W0002/
...
```

## Pipeline

```text
Load → Visualize GT → Explore sizes → Preprocess → Detect → Score → POD
```

| Stage | Code | Role |
|-------|------|------|
| **Load** | `src/loader.py` | Radiographs, optional masks, GT → `WeldSample` / `BoundingBox` |
| **Visualize GT** | `scripts/visualize_gt.py` | Overlay GT boxes on raw (+ mask) to trust labels |
| **Explore** | `src/explore.py`, `scripts/explore_gt.py` | Size stats; POD size metric = equivalent diameter |
| **Preprocess** | `src/preprocess.py` | Flatten background → light denoise → robust normalize |
| **Detect** | `src/detect.py`, `scripts/detect_preview.py` | Threshold → connected components → boxes |
| **Score** | `src/score.py` | IoU matching → hits / misses / false alarms |
| **POD** | `src/pod.py` | Detection rate vs equivalent diameter |
| **Phase 1 run** | `scripts/run_phase1.py` | End-to-end score overlays + POD curve + metrics JSON |

### Size metric (POD x-axis)

\[
d_{\mathrm{eq}} = 2\sqrt{A/\pi}
\]

diameter of a circle with the same area as the GT box. Locked in during Explore before detection/scoring.

### Scoring

A GT box is a **hit** if matched one-to-one to a detection with IoU ≥ threshold (default **0.3**, greedy best-IoU matching). Unmatched GT → **miss**; unmatched detections → **false alarms**. Precision / recall / F1 follow from those counts.

### Baseline detector (default)

1. Preprocess radiograph  
2. Keep dark residuals below a threshold (default polarity `dark`, `threshold=3`)  
3. Connected components → axis-aligned boxes  
4. Drop blobs smaller than `min_area` (default 20 px²)  

Default detection runs on the **full image** (general baseline). An optional weld-border ROI is available but off by default (see below).

## Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
```

Run commands from the **project root**.

## Usage

```bash
# Trust labels
python scripts/visualize_gt.py --image-ids 1 2 5

# Defect size inventory + histograms
python scripts/explore_gt.py

# Preprocess before/after preview
python scripts/preprocess_preview.py --image-ids 1 2 5

# Baseline detections vs GT (visual)
python scripts/detect_preview.py --image-ids 1 2 3 5 --threshold 3

# Optional experimental ROI (not the default)
python scripts/detect_preview.py --image-ids 1 2 3 5 --weld-roi

# Full Phase 1: detect → score → POD
python scripts/run_phase1.py
python scripts/run_phase1.py --threshold 3 --iou 0.3

# Threshold sweep (FA vs recall / F1)
python scripts/sweep_operating_point.py
```

Outputs land under `results/` (`gt_overlays/`, `explore/`, `preprocess/`, `detect/`, `phase1/`).

## Repo layout

```text
src/           Reusable library (loader, explore, preprocess, detect)
scripts/       CLI entry points
data/          GDXray Welds (local only, gitignored)
results/       Generated figures (gitignored)
requirements.txt
.gitignore
```

## W0001 snapshot (Explore)

- **10** images, **641** labeled defects  
- Median equivalent diameter ≈ **18.5 px** (wide range; some boxes are very elongated)

## Results (Phase 1 polish)

Scoring uses greedy one-to-one matching with **IoU ≥ 0.3**. Figures and JSON live under `results/phase1/` (`W0001_pod_curve.png`, `W0001_metrics.json`, `operating_point_sweep.json`, score overlays).

### Operating point (threshold sweep, full image)

| Threshold | Precision | Recall | F1 | False alarms | Hits |
|-----------|-----------|--------|----|--------------|------|
| 2.0 | 0.042 | 0.349 | 0.076 | 5063 | 224 |
| 2.5 | 0.061 | 0.290 | 0.100 | 2881 | 186 |
| **3.0** | **0.074** | **0.226** | **0.112** | **1803** | **145** |
| 3.5 | 0.083 | 0.178 | 0.113 | 1255 | 114 |
| 4.0 | 0.104 | 0.156 | 0.125 | 860 | 100 |

**Default reported baseline: `threshold=3`.** It balances recall and FA rate for demos. Among full-image settings, **F1 peaks at `threshold=4`** (fewer FAs, lower recall). Lower thresholds recover more GT hits but explode false alarms—mostly weld-edge residuals after flatten.

### POD interpretation (short)

At `threshold=3`, binned POD vs equivalent diameter generally **rises from ~0.05 (tiny) to ~0.42 (mid/large)**, which is the expected NDE trend: larger indications are easier to catch with a local-contrast detector. The **largest size bin dips** (~0.22): many “large” GT boxes are long/coarse rectangles, so a small detected blob often fails IoU even when it sits on a real indication. Treat POD here as performance **vs this annotation protocol**, not as an absolute physical guarantee.

W0002 notes that ideal masks were drawn **manually** and are **not perfect**; box GT inherits that subjectivity. Overlays (yellow misses / magenta FAs) are as important as the scalar metrics.

### Optional weld-border ROI (small experiment)

Rim FAs are common after high-pass flatten. An experimental ROI (`--weld-roi`) keeps only the interior between top/bottom-connected dark “outside” regions (plus a small edge margin).

At `threshold=3`:

| Mode | Precision | Recall | F1 | FA | Hits |
|------|-----------|--------|----|----|------|
| Full image | 0.074 | 0.226 | 0.112 | 1803 | 145 |
| `--weld-roi` | 0.127 | 0.204 | **0.157** | 898 | 131 |

ROI **cuts false alarms roughly in half** and raises F1, with a modest recall cost. It remains **opt-in** so the default pipeline stays general; documented here as a measured tradeoff, not the required path.

## Next steps

1. Optional: pixel-level scoring with W0002 masks  
2. Phase 2 — active thermography on controlled flat-bottom-hole panels  

## References

- Domingo Mery et al., GDXray: The Database of X-ray Images for Nondestructive Testing, *J Nondestruct Eval* (2015).  
- Project data under `data/Welds/*/W000*_readme.txt` for series-specific notes.
