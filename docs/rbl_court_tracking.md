# RBL — court tracking on continuous play (2026-11-28; backward fill added 2026-11-30)

The mapping check (`docs/rbl_mapping_check.md`) found that the lane detector is accurate but misses about a
quarter of main-camera frames, mostly mid-court transition views. `courtvision/court_tracker.py` carries the
court homography through those frames:

1. **Prior:** the previous frame's homography, moved by the camera motion between the two frames (ORB +
   RANSAC on floor pixels, broadcast graphics excluded).
2. **Refinement against the whole FIBA court** (`fiba_court.full_court_lines`: both halves, sidelines,
   centre line, centre circle). Each projected model point searches along the line normal for the nearest
   white-line pixel, and Huber-weighted Gauss-Newton updates H, with the search window shrinking over 4
   rounds (24 → 4 px). Every frame is fitted to the painted court, so errors do not build up from frame to
   frame.
3. **Acceptance:** enough model points matched, at least half of the in-frame model on white pixels, lines in
   two directions, median residual ≤ 1.5 px, matched points spread over the frame, camera above the floor.
4. **(Re)initialisation** from `detect_lanes` at the start, after a shot cut (HSV histogram correlation
   < 0.5) or after 3 consecutive failed refinements. The detected lane's homography must pass the same
   full-court refinement and acceptance, so a lane-shaped false detection must also fit the rest of the court.
   While lost, detection runs on the first frame and then on every 3rd frame (`detect_every_lost`).
5. **Backward fill** (added 2026-11-30, section below): while lost, each frame is kept compactly (line and
   floor masks as packed bits, greyscale as lossless PNG, about 570 kB per frame, at most 300 frames). When
   the court is found again, the tracker runs backwards through the kept frames with the same prior,
   refinement and acceptance. A shot cut empties the buffer. These frames get status `tracked_back`.

Script: `scripts/rbl_track_check.py`. Tables: `results/rbl/tracking/tracking_frames.csv` (one row per frame:
status, reason, metrics, H) and `tracking_summary.txt`. Contact sheets are in `courtvision_data/rbl/tracking/`
(not committed). Unit tests: `tests/test_court_tracker.py` (synthetic court, 8 tests).

## Setup

- Footage: the two in-sample games, same 20:00–30:00 windows as the mapping check, **5 frames per second**
  (3,000 frames per game).
- The window is split into 60 s chunks that each start cold (no state carried over), so the runs can go in
  parallel. This costs a little coverage at each chunk start, which a real single pass would not lose.
- Default parameters. The acceptance thresholds in `TrackParams` were set while developing on these two
  games, so they are **provisional, in-sample**.
- Comparison with the mapping check's independent lane detections (one frame every 2 s, 300 per game): on
  frames where the tracker carried the court from the previous frame (`tracked`, so that frame's lane
  detection was not used), the maximum distance between the tracker's projected lane corners and the
  detected corners.

## Results (forward-only tracker, 2026-11-28)

The tables in this section are from the first version, before the backward fill. The section
"Backward fill and detection cadence" below has the current numbers.

| | BK Arena | Petit Stade |
|---|---|---|
| Frames with an accepted homography | **71 %** (31 detected + 2,101 tracked) | **43 %** (25 + 1,256) |
| Frames with none | 868 | 1,719 |
| On the 300 mapping-check frames: correct trusted lane | 175 | 106 |
| … tracker has H | 213 | 129 |
| … lane only (tracker missed a frame the detector got) | **0** | **0** |
| … tracker only | 38 | 23 |
| Agreement with lane detections (tracked frames) | 169 frames: median 2.8 px, p90 5.2 px, ≤ 10 px 97 % | 99 frames: median 5.6 px, p90 8.5 px, ≤ 10 px 93 % |
| False trusted lanes from the mapping check | 46080: rejected; 47280, 52680: tracked, correct court | 45660: rejected |
| Time per frame (10 workers sharing the CPU) | median 0.9 s, mean 2.4 s | median 2.3 s, mean 4.2 s |

### Disagreements are lane-detector errors

The five worst disagreements (BK 51540 at 65 px, 41460 at 22 px, PS 49860 at 21 px) and the two false-lane
frames that were tracked (BK 47280, 52680) were drawn at full size with the tracker's whole court and the
detected corners. In all of them **the tracker's court lies on the painted lines**:

- 51540, 41460, 49860: the detected lane corner is the one that is off: 20–70 px away from the painted
  corner, on a player or along the lane edge.
- 47280, 52680: the lane detector took the centre-circle logo for a lane. The tracker placed the centre line,
  centre circle, sidelines and far 3-point arc correctly.

So the agreement numbers above are a bound on the *lane detector's* error as much as the tracker's. The
tracker fits several hundred points over the whole visible court (median residual 0.5–1 px), while the lane
fit uses 4 corners.

### Why frames have no homography

| Reason | BK Arena | Petit Stade |
|---|---|---|
| lost, lane detector found no trusted lane (`detect:no_trusted_lane`) | 832 + 7 mixed | 1,681 + 2 mixed |
| shot cut, then no lane | 32 | 57 |
| tracking or detection refinement rejected | ~30 | ~40 |

Tracking almost never fails once it has the court. Frames with no homography are frames where the tracker is
lost and waiting for a lane. Contact sheets of 48 randomly chosen no-homography frames per game (by eye):

- **Most are not main-camera views:** timeouts, huddles, bench, scorer's table, crowd, close-ups, baseline and
  under-basket cameras. At Petit Stade this window includes a long timeout. These frames should have no
  homography.
- **Main-camera wide views missed:** about 13 of 48 at BK Arena, about 6 of 48 at Petit Stade. They are
  mid-court views (centre circle, sidelines, one lane cut by the frame edge) in shots that *start* away from
  the lane. Example: BK 45024–46140, 37 s of play with no lock until the camera reaches the lane at 46146,
  after which the tracker holds.
- Counted from the CSV: frames with no homography that come **before the first lock in the same shot** (shot =
  between cuts or chunk starts): BK 204 (7 % of frames), PS 158 (5 %). Running the tracker backwards from the
  first lock would recover these. The by-eye estimate at Petit Stade is somewhat higher than 158, so some
  wide shots never show a trusted lane at all.

### Speed

Cost is dominated by lane detection while lost (1,736 detection runs at Petit Stade, 877 at BK Arena).
Tracked frames are fast. Most detection runs are on frames that are not court views at all.

## Backward fill and detection cadence (2026-11-30)

Same windows, same 5 fps, same chunking, default parameters; nothing was tuned on these results.
`results/rbl/tracking/` now holds this run. The forward-only results are in git history (commit c69922d).

| | BK Arena before → after | Petit Stade before → after |
|---|---|---|
| Frames with a homography | 71 % → **77 %** (2,132 → 2,319) | 43 % → **47 %** (1,281 → 1,418) |
| … of which `tracked_back` | – → 237 | – → 147 |
| Lane detection runs | 877 → **341** (−61 %) | 1,736 → **619** (−64 %) |
| Mapping-check frames: lane only / tracker only | 0 / 38 → **0 / 59** | 0 / 23 → **0 / 35** |
| Agreement, forward-tracked frames | median 2.9 px, p90 5.1 px (was 2.8 / 5.2) | median 5.6 px, p90 8.5 px (unchanged) |

False trusted lanes: BK 46080 and 52680 are now backward-filled with the correct court, BK 47280 is
tracked with the correct court, and PS 45660 still has no homography.

- Backward-filled frames rarely coincide with a trusted lane (they come before the lane is found), so the
  independent agreement check covers only 2 of them (2.6 and 2.8 px). **Accuracy was checked by eye
  instead:** 18 random `tracked_back` frames per game, including BK 46080 and 52680, drawn at 640×360 with
  the whole court. In all 36 the sidelines, centre line, centre circle, lanes and 3-point arcs lie on the
  painted lines. This is a visual check at thumbnail scale, not a pixel measurement.
- A few frames move from `tracked` to `tracked_back`. With detection on every 3rd lost frame, the lock can
  come up to 2 frames later, and the backward fill covers those frames.
- Time per frame is not comparable with the first run. Memory forced 4 workers instead of 10: with 10, the
  first attempt ran out of RAM on this 7.6 GB machine. The count of detection runs is the like-for-like
  speed measure. On the 4-worker run the mean was 1.2 s (BK) and 0.8 s (PS) per frame.
- One chunk of the out-of-memory attempt ended 3 frames early because a video read failed silently. It
  was rerun, and the script now raises an error on a failed read instead of ending the chunk.

## Conclusion and next step

- **Tracking solves the accuracy side and most of the mid-court gap:** zero frames lost relative to the lane
  detector, 23–38 extra frames on the sampled set, and the false lanes are either rejected or overridden by
  the correct court.
- **Backward fill (done 2026-11-30):** +6 points of coverage at BK Arena and +4 at Petit Stade, and 61–64 %
  fewer lane-detection runs.
- **Remaining coverage gap:** wide shots that never show a trusted lane. Next fix: **full-court
  initialisation** from mid-court features (centre circle + sidelines + centre line).
- **Speed:** a "no floor, skip detection" gate does not work. The floor mask covers 64–99 % of the frame even
  on close-ups and scorer's-table shots (measured on 6 Petit Stade frames). Skipping non-court shots would
  need a shot-type classifier.
- Open checks:
  - **Held-out games:** run the same check before trusting the acceptance thresholds.
  - Main-camera coverage is by eye from thumbnails. A labelled shot-type set would make it exact.
  - Chunk-cold starts slightly understate coverage relative to a single pass.
