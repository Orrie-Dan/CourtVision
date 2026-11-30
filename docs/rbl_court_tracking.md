# RBL — court tracking on continuous play (2026-11-28, reviewed 2026-11-30)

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

## Results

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

## Conclusion and next step

- **Tracking solves the accuracy side and most of the mid-court gap:** zero frames lost relative to the lane
  detector, 23–38 extra frames on the sampled set, and the false lanes are either rejected or overridden by
  the correct court.
- **Remaining coverage gap:** shots that start at mid-court. Two fixes, cheapest first:
  1. **Backward pass:** process each shot forward, then track backwards from the first lock to the shot
     start. The video is processed offline, so this costs only the tracking. Upper bound measured above:
     5–7 % of all frames.
  2. **Full-court initialisation** from mid-court features (centre circle + sidelines + centre line) for shots
     that never show a lane.
- **Speed:** skip lane detection on frames that are clearly not court views (little floor in the floor mask),
  and run detection every few frames while lost instead of on every frame.
- Open checks:
  - **Held-out games:** run the same check before trusting the acceptance thresholds.
  - Main-camera coverage is by eye from thumbnails. A labelled shot-type set would make it exact.
  - Chunk-cold starts slightly understate coverage relative to a single pass.
