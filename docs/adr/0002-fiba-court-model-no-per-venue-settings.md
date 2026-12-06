# ADR-0002: FIBA court model; no per-venue or per-game settings

- Status: accepted (owner, 2026-11-24)
- Date: 2026-11-24, recorded 2026-12-06

## Context
The first RBL lane detector used per-venue colour ranges and overlay boxes, tuned on the same frames as the
ground truth. That only proved it on two games. The owner: "every FIBA court should fit this system". The
target is Rwandan courts with FIBA markings, not FIBA's own tournament broadcasts.

## Decision
- Court geometry comes only from the FIBA standard (`fiba_court.py`).
- Parameters are fixed in-sample and may not depend on venue, team or game.
- Anything that differs per video (graphics, colours) is estimated automatically from that video.

## Consequences
- The colour detector (`rbl/lane_detect.py`, `rbl/venues.py`) is legacy.
- Adding a venue needs no code or configuration.
- NFR-GEN-02 is checked in code review.

## Alternatives considered
Per-venue calibration files: lower effort per venue at first, but they break zero-manual and hide overfitting.
