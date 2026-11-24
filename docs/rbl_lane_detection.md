# RBL — per-frame lane detection: status and results

Target footage: Rwanda Basketball League playoff broadcasts by OSN (Okapi Sports Network), FIBA courts.

| Venue key | Game | Video |
|---|---|---|
| `bk_arena` | Patriots vs REG BBC, 2026-08-05, BK Arena | YouTube `VYEK0nB0Gds`, 124 min, 720p |
| `petit_stade` | APR BBC vs RSSB Tigers (G5), 2026-08-14, Petit Stade | YouTube `kAj-de7qp5Q`, 134 min, 720p |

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

## Method (`courtvision/rbl/lane_detect.py`)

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

## Known issues / next fixes

1. In wide shots return every lane, and never prefer a partial lane over a complete one.
2. Reject thin sideline strips and lettering (PS 89887, 50071): e.g. require the lane to lie inside the
   court (wood on the court side of both lane lines) or a minimum short-side length relative to the long side.
3. Small far lanes in very wide shots (BK 119040): add a minimum lane size for trusting corners, or rely on
   the full court model.
4. Heavily occluded lanes are rejected as ambiguous (PS 79029, 103160): acceptable for now.

## Next stage

Full FIBA court model fitted per frame from the lane corners plus baseline/sideline edges and the 3-point
arc, so that coordinates stay accurate away from the lane.
