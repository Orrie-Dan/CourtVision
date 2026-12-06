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
  fiba_court.py         FIBA half-court line model (metres; line centrelines and painted-lane corners)
  line_lane_detect.py   per-frame lane detection from the white court lines + FIBA model fit; no per-venue settings
  overlays.py           broadcast graphics (score bug, logos) found automatically per video
  rbl/                  Rwanda Basketball League broadcasts (FIBA courts)
    venues.py           per-venue colour ranges and overlay boxes (used only by the colour detector)
    lane_detect.py      colour detector: painted-lane colour -> 4 corners (superseded by line_lane_detect)
    annotate.py         one-page ground-truth tool (click 4 lane corners per frame)
    video.py            frame sampling from the game videos
scripts/rbl_lane_eval.py     sample frames, detect, build the ground-truth page, score (--detector colour|lines)
scripts/rbl_heldout_eval.py  held-out RBL games: annotation page, then score the line detector
scripts/rbl_mapping_check.py continuous play: trusted-lane coverage + homography error on lines the fit never uses
notebooks/
  courtvision_phase3.ipynb   current notebook (run on Kaggle)
  archive/                   original Phase 3 notebook + handover, unmodified
docs/vision.md               end goal, milestones, metrics and targets (start here)
docs/plan.md                 development plan: phases, tasks, exit criteria, what we need
docs/requirements.md         functional and non-functional requirements (SRS)
docs/architecture.md         target architecture and where existing modules fit
docs/sdlc.md                 development process, Definition of Done, testing
docs/adr/                    architecture decision records
docs/project/                work plan (milestones, sprints, backlog), risk register, sprint notes
docs/phase3_calibration.md   conventions, findings, removed-code map, next stages
docs/rbl_lane_detection.md   RBL lane detector: method, in-sample and held-out results
docs/rbl_mapping_check.md    RBL coverage over continuous play and accuracy away from the lane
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
.venv/Scripts/python scripts/rbl_lane_eval.py --detector lines --gt results/rbl/stage1/rbl_lane_ground_truth.json
.venv/Scripts/python scripts/rbl_heldout_eval.py [--gt rbl_heldout_ground_truth.json]   # held-out games
.venv/Scripts/python scripts/rbl_mapping_check.py [--workers 10]   # coverage + accuracy away from the lane
```

Held-out game videos go in `courtvision_data/rbl_heldout/` (file names in `scripts/rbl_heldout_eval.py`).

## Local tests

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-dev.txt
.venv/Scripts/python -m pytest tests
```
