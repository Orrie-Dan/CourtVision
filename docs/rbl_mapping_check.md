# RBL — mapping check on continuous play (2026-11-25)

This check asks two questions about the white-line lane detector (`docs/rbl_lane_detection.md`) that the
lane-corner ground truth cannot answer:

1. **Coverage:** in continuous play, what share of frames get a trusted lane, and how long are the gaps
   between them?
2. **Accuracy away from the lane:** the homography is fitted from the 4 lane corners only. How far off is
   it at the sidelines, the centre circle and the centre line?

Script: `scripts/rbl_mapping_check.py`. Tables: `results/rbl/mapping/mapping_frames.csv` (one row per frame:
status, score, detect time, per-line errors) and `mapping_summary.txt`. Frames, overlays and contact sheets
are in `courtvision_data/rbl/mapping/` (not committed).

## Setup

- Footage: the two in-sample games (`bk_arena` and `petit_stade`), 20:00–30:00 of each video (first-quarter
  play, including a timeout at Petit Stade), one frame every 2 s. That is 300 frames per game, every frame
  in the window with no selection.
- Detector: `detect_lanes` with per-video automatic graphics masks and default parameters. Nothing was tuned
  for this check.
- Accuracy without clicks: each FIBA line is projected through the top trusted lane's homography. At every
  projected point in the frame, the distance to the nearest white-line-mask pixel is measured in pixels and
  in court centimetres (pixel distance divided by the local scale across the line). The per-frame error of
  a line is the median over its points, capped at 50 px.
  - **Independent lines** are never used by the detector: near and far sideline, centre line, centre circle.
  - **Selection lines** are used to choose between candidate quads, not to fit the homography: baseline
    outside the lane, 3-point line, free-throw semicircle.
- Limits of this measure:
  - It only sees error *across* a line, not along it.
  - It can snap to a different nearby white line.
  - A line that is hidden or not painted (for example under a floor logo) looks like an error.

## Coverage

| | BK Arena | Petit Stade |
|---|---|---|
| Frames | 300 | 300 |
| Main-camera frames (by eye, from contact sheets; ± a few) | ~239 | ~141 (long timeout + close-ups in this window) |
| Top lane trusted (`detected`) | 178 | 107 |
| … of which false (checked by eye, below) | 3 | 1 |
| **Correct trusted lane / main-camera frames** | **~73 %** | **~75 %** |
| `partial` / `none` | 8 / 114 | 1 / 192 |
| Gaps between trusted frames: count, median, longest | 33, 4 s, 58 s | 26, 8 s, 110 s |

Raw coverage over all frames is 59 % / 36 %, but most untrusted frames are not main-camera views: timeouts,
huddles, bench, crowd, close-ups, under-basket and baseline cameras, replays. On the contact sheets, every
correct trusted lane is on a main-camera frame.

Why main-camera frames fail (by eye; not counted exactly):
- **Most:** mid-court framing during transitions. The lane is cut by the frame edge or is out of view, and
  only the centre circle, centre line, sidelines and part of a 3-point arc are visible. A lane-only detector
  cannot calibrate these.
- **Some:** the whole lane is in the frame but nothing is returned. There are more of these at Petit Stade,
  where the main camera is lower and players stand in the lane.
- **A few:** `partial` (a corner at the frame edge or under a graphic).

## False trusted lanes

Every trusted lane scoring under 30 m (67 frames) was checked at full size. Four are wrong:

| Frame | Score (m) | What it is |
|---|---|---|
| PS 45660 | 22.1 | backboard rectangle, baseline camera |
| BK 52680 | 22.3 | mid-court view: centre circle / centre line / floor logo taken as a lane |
| BK 47280 | 23.9 | same, mid-court |
| BK 46080 | 24.5 | same, mid-court |

That is 4 of 285 trusted lanes (1.4 %), all just above the 22 m threshold. A 25 m threshold would remove
all four, but also about 7 correct Petit Stade lanes, where real lanes often score 25–30 m. That threshold
would also be chosen in-sample, so it is **not** adopted. Two better fixes: check the projected sidelines
and baseline for support, or reject lanes that are inconsistent over time (see Next step).

## Accuracy away from the lane

Correct trusted lanes only (the 4 false ones excluded). The table gives, per line, the median over frames
of the per-frame median error, the 90th percentile, and the share of frames with a median within 5 px.

| Line | Group | BK frames | BK median px / cm | BK p90 cm | PS frames | PS median px / cm | PS p90 cm |
|---|---|---|---|---|---|---|---|
| near sideline | independent | 169 | 2.9 / 4.9 | 9.2 | 100 | 2.0 / 2.2 | 9.3 |
| far sideline | independent | 169 | 2.2 / 10.7 | 17.2 | 100 | 4.0 / 16.8 | 18.9 |
| centre circle | independent | 108 | 1.0 / 2.3 | 9.9 | 22 | 2.9 / 3.8 | 8.5 |
| centre line | independent | 43 | 7.0 / 9.0 | 33.1 | 7 | 14.8 / 18.3 | 28.2 |
| 3-point line | selection | 175 | 1.0 / 1.7 | 3.5 | 106 | 4.2 / 7.1 | 8.9 |
| baseline outside lane | selection | 175 | 0 / 0 | 0 | 106 | 1.0 / 1.4 | 4.1 |
| free-throw semicircle | selection | 175 | 0 / 0 | 0 | 106 | 0 / 0 | 1.8 |

What this shows (confirmed from the numbers and the overlays, except where marked):
- **The lane homography holds well across the visible half court.**
  - Near sideline: 2–5 cm median (p90 about 9 cm).
  - Centre circle, 14 m from the baseline: 2–4 cm.
  - Far sideline: 11–17 cm. It is only 2–4 px in the image, but the far side is compressed to about 20 px
    per metre.

  For comparison, a player's stance is roughly 30–50 cm wide, so these errors are small for court-position
  analytics.
- **The centre line looks worse (9–18 cm median, about 30 cm p90), from few frames.** Hypothesis, not
  checked: this is mostly the measurement, not the homography. The centre line passes under the large
  floor logo at both venues and often sits at the frame edge, while the centre circle at the same distance
  from the baseline is 2–4 cm off.
- **Single-frame worst cases** (up to the 50 px cap) were checked by eye on 5 frames. All 5 were correct
  lanes where the line was barely in the frame or hidden. So per-frame maxima overstate the error; use the
  medians over frames.

## Speed

During this run the detector took a median of 6.3–6.6 s per frame (p90 about 9 s) with 10 workers
sharing the CPU. That is after the 7× speed-up to `_candidate_quads` / `_side_support`
(one core, idle machine: median 1.4 s per frame, previously 9.6 s). The speed-up gives bit-identical
detections on all 100 lane-GT frames (54 lanes).

## Conclusion and next step

- **Accuracy is not the bottleneck.** Wherever a trusted lane exists, the homography is good to about 5 cm
  on the near side and 10–17 cm on the far sideline. Fitting the full court would mainly help the far side,
  and that can wait.
- **Coverage is the bottleneck.** About a quarter of main-camera frames get no trusted lane, mostly
  mid-court transition views. These happen inside continuous main-camera shots, as the camera pans from one
  lane through mid-court to the other.
- **Next: carry the homography over time** (option 3). Run full detection at shot starts and when tracking
  is lost. In between, refine the previous homography against nearby white lines: centre circle, sidelines,
  3-point arcs. This should cover most mid-court frames. It should reject the false lanes, which jump away
  from the tracked court. And it removes most of the detection cost.
- Full-court detection from mid-court features (centre circle + sidelines) remains the fallback for shots
  that *start* at mid-court.
- Open checks:
  - Coverage numbers are by eye on thumbnails. A labelled shot-type set would make them exact.
  - These are in-sample games. The held-out games should get the same check once the next step is built.
  - Player footpoints were not mapped here (needs ultralytics and `best.pt`, which are on Kaggle).
