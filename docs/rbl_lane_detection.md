# RBL — per-frame lane detection: status and results

Target footage: Rwanda Basketball League playoff broadcasts by OSN (Okapi Sports Network), FIBA courts.

| Venue key | Game | Video |
|---|---|---|
| `bk_arena` | Patriots vs REG BBC, 2026-08-05, BK Arena | YouTube `VYEK0nB0Gds`, 124 min, 720p |
| `petit_stade` | APR BBC vs RSSB Tigers (G5), 2026-08-14, Petit Stade | YouTube `kAj-de7qp5Q`, 134 min, 720p |

Held-out games (never looked at while tuning; `scripts/rbl_heldout_eval.py`):

| Key | Game | Video |
|---|---|---|
| `bk_arena_20260717` | Patriots vs APR BBC, 2026-07-17, BK Arena | YouTube `jYNyM1uYQcg` |
| `petit_stade_20260724` | RSSB Tigers vs APR BBC, 2026-07-24, Petit Stade | YouTube `aLmH5p3syZI` |

## Current status (2026-11-25)

The current detector is the **white-line detector** (`courtvision/line_lane_detect.py`). It needs no
per-venue settings. The colour detector described further down (`courtvision/rbl/lane_detect.py`, per-venue
colour ranges and overlay boxes) has been replaced and is kept for reference.

**Method.** White-line mask (top-hat of V, low saturation, limited to the floor and the lines right beside
it) → Hough lines, merged and refit → every quadrilateral of two roughly opposite lines and two lines crossing
them whose sides are covered by white pixels → for each such quad and each choice of baseline side, the
homography from the FIBA lane (`fiba_court.py`) projects the whole half-court model (lane, free-throw
semicircle, no-charge arc, baseline, 3-point line). Score = metres of model line that land on white pixels,
minus white found just beside the lines. Lanes scoring at least 22 m are returned, best first. A second lane
is kept only if it sits where the first lane's homography puts the far end. Broadcast graphics are found
automatically for each video (`overlays.py`). A lane is `partial` (not trusted) if a corner is outside the
frame or under a graphic, or its shortest side is < 80 px.

Note: the homography comes only from the 4 lane corners. The rest of the model only picks between candidate
quads; it does not refine the fit.

**In-sample** (the same 50 GT frames as the colour detector, `results/rbl/stage1/rbl_lane_ground_truth.json`;
figures from commit 5f87d0d): BK Arena 15/16 visible lanes found, Petit Stade 8/10, worst max-corner error
4.7 px, 0 lanes on the 24 frames with no lane visible. `results/rbl/lines/` still holds the run from before
that commit (14/16, 6/10).

**Held-out** (2 games, 50 frames drawn before the detector ran, 29 with the lane visible;
`results/rbl/heldout/heldout_scores.csv`). These were checked once and not used to choose parameters:

| | Held-out |
|---|---|
| Visible lanes with a returned lane | 27 / 29 (missed: BK 74662, PS 135855) |
| … nearest returned lane within 10 px | 27 / 27; median max-corner 2.6 px, worst 8.4 px |
| Top lane trusted (`detected`) | 24, all within 10 px; median 2.5 px |
| Lanes on the 21 "not visible" frames | 3: BK 43767, BK 161168 (`partial`), PS 184502 (**trusted**, score 23.6 m, just above the 22 m threshold) |

A `smooth_grow_px` of 41 (picked in-sample) was tried once on the held-out set and not adopted
(`heldout_scores_smooth41.csv`): it found 26/29 lanes, but two good lanes got worse (10–18 px).

**Open issues.**
1. One trusted false lane on held-out frames (PS 184502), scored just above the threshold.
2. Two visible lanes missed on held-out frames (BK 74662, PS 135855); not yet inspected.
3. Corner accuracy is only measured at the lane. Mapping accuracy elsewhere on the court, and how many
   live-play frames get a trusted lane at all, are covered in `docs/rbl_mapping_check.md`.

## Footage survey (2026-11-24)

- Multi-camera broadcast. The main game camera (high, on one sideline, panning between halves, moderate
  zoom) gives roughly 70–80 % of frames; the rest are close-ups, bench, under-basket and baseline cameras,
  replays and graphics.
- Shot cuts (ffmpeg scene score > 0.35, not checked by eye): 6.0 / min (BK), 6.8 / min (PS); median shot
  2.7 / 3.6 s, but main-camera shots last 20 s to several minutes.
- The lane is **painted solid** (slate grey at BK, navy at PS) on light wood and the out-of-bounds apron is
  green (navy behind one baseline at PS). OSN graphics sit at fixed positions (score bug, logos).
- Consequence: calibrate each frame independently from the painted lane instead of propagating; the
  frame-to-frame drift problem of Phase 3 does not arise.

## Colour detector (superseded) — method (`courtvision/rbl/lane_detect.py`)

Colour mask per venue (`venues.py`) → speckle removal and gap closing → per component (merging pieces split
by a player) convex hull → 4-gon → each side refit as the dominant RANSAC line among nearby boundary pixels
→ corners = side intersections → plausibility checks (convex, fill ≥ 0.75, sides, angles, area ≥ 6000 px).
Orientation from wood: the baseline/free-throw pair is the opposite pair with the clearly larger contrast
in wood just outside them; the baseline is its low-wood side. Ambiguous frames are rejected.
Status `partial` = the lane touches the frame border or an overlay (corners not trusted).

Manual inputs: per venue, lane and wood HSV ranges and the overlay boxes (~10 min per venue).

## Results (2026-11-24)

200 frames sampled evenly over each full game (`scripts/rbl_lane_eval.py`,
`results/rbl/stage1/lane_detections.csv`): lane found in 99 (BK, 5 partial) and 92 (PS, 22 partial).

Ground truth: 50 frames (25 per venue) drawn uniformly from the samples, independent of the detector
(`gt_frames.json`); user clicked the 4 painted-lane corners or marked "not visible"
(`rbl_lane_ground_truth.json`; scores in `lane_ground_truth_scores.csv`). A first round clicked the court
corners instead of the lane's baseline corners (labels unclear) and is kept only for reference
(`rbl_lane_ground_truth_v1_court_corners.json`).

| | Frames |
|---|---|
| Lane visible (user) | 26 |
| … detected, complete | 21 |
| … detected, but the *other* lane (wide shot, partial at the frame edge) | 3 (PS 129704, 130910, 134530) |
| … missed | 2 (BK 51975, BK 200636) |
| Not visible (user) | 24 |
| … false detection `detected` | 1 (PS 89887: navy strip at the far sideline) |
| … false detection `partial` | 2 (PS 17494 dark box in a bench shot, PS 50071 navy sideline lettering) |

Corner accuracy on the 21 complete detections (max corner error per frame):

- **18 / 21 within 10 px**; median 6.9 px; best 3.8 px. Per-frame mean corner error 3.4–5.9 px on those 18.
- Over the limit: BK 53093 (10.3 px), PS 83855 (14.4 px, near baseline corner), BK 119040 (77 px: far lane
  in a very wide half-time shot, baseline-upper corner pulled along the apron).
- Free-throw corners are tighter (mostly 1–5 px) than baseline corners (mostly 4–10 px). Detected corners
  sit ~3–6 px inside the clicked ones on average, largest at the near baseline corner — consistent with
  clicks on the outer edge of the paint/white line and the colour mask losing the blurred edge pixels.

For comparison, Phase 3's best on SportsMOT (keyframe propagation from a manual anchor) was 9.6 px max at
the references. Here no anchor or propagation is needed.

**Caveats:** one game per venue; the detector was tuned on the same 400 sampled frames (some ground-truth
frames, e.g. BK 51975 and PS 40419, were inspected while tuning), so these numbers are in-sample. A
held-out check on other games is needed before treating them as general.

## Fixes after the first scoring (2026-11-24)

1. **All lanes, complete first** (`detect_lanes`): every candidate is oriented and checked (not only the
   largest); overlapping duplicates are dropped; complete lanes rank before partial ones. Scoring matches
   the clicked lane to the nearest detected lane.
2. **Lane must lie inside the court:** at least one lane line needs ≥ 0.4 wood beside it. All 13 sampled
   detections below 0.4 were inspected and all were false (dark boxes, clothing, sideline lettering); all
   true lanes scored ≥ 0.4.
3. **Small lanes are not trusted:** shortest side < 80 px → `partial` (`lane_too_small`).

Effect on the 400 sampled frames: all 6 trusted false detections found by inspection are gone (BK 21796,
138042, 152572; PS 89887, 174346, 193651); 12 PS frames moved partial → detected (complete lane now
preferred); 19 frames moved detected → partial for `lane_too_small`, all very wide pre-game / half-time /
full-time shots (checked by eye on 8 of them). Totals: BK 76 detected + 23 partial, PS 77 + 11.

Against the ground truth:

| | Before fixes | After fixes |
|---|---|---|
| Clicked lane detected as complete (of 26 visible) | 21 | 23 |
| … within 10 px | 18 | 19 |
| … median / worst max-corner error | 6.9 / 77 px | 7.0 / 16 px |
| Trusted detections on "not visible" frames | 1 | 0 |

The wide shots PS 129704 / 130910 / 134530 now return both lanes; the clicked one scores 9.0 / 10.4 /
16.0 px. BK 119040 (77 px) is now `partial`. Still over 10 px: BK 53093 (10.3), PS 130910 (10.4),
PS 83855 (14.4), PS 134530 (16.0); lane size does not separate them from good detections (shortest
sides 96–179 px), so the size threshold was not raised. Untrusted (`partial`) but wrong: BK 51975 (baseline
corners 300–400 px off) and the non-lane frames PS 40419 / 124877 — earlier only the largest candidate was
tried, now a smaller one can pass as `partial`.

## Colour detector — known issues (at the time it was replaced)

1. A few trusted lanes are 10–16 px off, mostly at the near baseline corner.
2. Heavily occluded lanes are rejected as ambiguous (PS 79029, 103160).
3. Ground truth is small (26 visible lanes) and was looked at while fixing; a held-out set is needed.

## Next stage

See `docs/rbl_mapping_check.md`. It measures coverage over continuous play and accuracy away from the lane,
and those results decide between fitting the full court (baseline, sidelines, 3-point arc) and carrying the
homography over time.
