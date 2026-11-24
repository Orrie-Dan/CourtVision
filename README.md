# CourtVision

Basketball broadcast analytics on SportsMOT sequence `v_00HRwkvvjtQ_c007` (300 frames, 1280×720):
player detection (YOLO26n) → tracking (optimized ByteTrack) → court calibration → top-down mapping.

## Layout

```
courtvision/            reusable package (imported by the notebook)
  config.py             sequence, detector/tracker parameters, court dimensions
  data.py               frame/checkpoint discovery, frame index <-> file id
  annotations.py        manual lane annotations (verbatim) + lane reconstruction + order check
  geometry.py           homogeneous lines / intersections / distances
  lane.py               seeded Hough line fitting -> lane corners; refinement from a prior
  court_mask.py         HSV court-floor mask
  motion.py             ORB + RANSAC frame-to-frame motion with diagnostics
  homography.py         image <-> lane-relative court homographies
  propagation.py        chained propagation (baseline)
  tracking.py           Phase 1-2 YOLO + ByteTrack (unchanged logic)
  viz.py                overlays and the landmark-selector page
  rbl/                  Rwanda Basketball League broadcasts (FIBA courts): per-frame lane detection
    venues.py           per-venue colour ranges and broadcast-overlay boxes (the only manual inputs)
    lane_detect.py      painted-lane detection -> 4 corners, no propagation or manual seed
    annotate.py         one-page ground-truth tool (click 4 lane corners per frame)
    video.py            frame sampling from the game videos
scripts/rbl_lane_eval.py     sample frames, detect, build the ground-truth page, score
notebooks/
  courtvision_phase3.ipynb   current notebook (run on Kaggle)
  archive/                   original Phase 3 notebook + handover, unmodified
docs/phase3_calibration.md   conventions, findings, removed-code map, next stages
tests/                       unit tests (no video frames needed)
```

## Running on Kaggle

The notebook imports `courtvision` from whichever of these it finds first:

1. a `git clone` of this repo at `/kaggle/working/Courtvision`, or
2. this repo uploaded as a Kaggle dataset and attached as input.

Also attach the dataset containing `best.pt`. SportsMOT frames are downloaded via `trackers` if not attached.

## RBL lane detection (local)

Game videos go in `courtvision_data/rbl/` (not committed; file names in `courtvision/rbl/venues.py`).

```
.venv/Scripts/python scripts/rbl_lane_eval.py                      # detect + contact sheets + ground-truth page
.venv/Scripts/python scripts/rbl_lane_eval.py --gt rbl_lane_ground_truth.json   # score
```

## Local tests

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-dev.txt
.venv/Scripts/python -m pytest tests
```
