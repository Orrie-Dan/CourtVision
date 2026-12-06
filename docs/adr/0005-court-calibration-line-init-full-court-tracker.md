# ADR-0005: Court calibration — line-based lane initialisation + full-court tracker

- Status: accepted
- Date: 2026-11-28 / 2026-11-30, recorded 2026-12-06

## Context
Per-frame lane detection is accurate (held-out median 2.6 px) but misses about a quarter of main-camera frames,
mostly mid-court views. Chained frame-to-frame propagation (Phase 3) drifted.

## Decision
Detect the lane from white lines + a FIBA model fit to initialise. Then track the court frame to frame: a
motion prior, then refinement against the whole FIBA court on every frame, with strict acceptance checks.
Re-initialise after cuts or failures, and fill backwards when the court is found again.

## Consequences
No drift (each frame is fitted to the painted lines); false lanes rejected by the full-court fit. Remaining gap:
shots that never show a lane, which need full-court initialisation (S1.1.2). The backward fill bounds live
latency (≤ 60 s look-back).

## Alternatives considered
Propagation from manual anchors (Phase 3): drift and manual work. Colour lane detector: per-venue settings.
Learned keypoint models: an option later if line-based coverage stalls; needs labelled court keypoints.
