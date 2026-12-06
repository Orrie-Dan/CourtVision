# ADR-0003: Evaluation discipline — held-out games and evidence levels

- Status: accepted (practice since 2026-11-24; agreed acceptance rule on 2026-11-24)
- Date: recorded 2026-12-06

## Context
Results tuned and measured on the same frames overstate accuracy. Several coverage figures so far were
estimated by eye.

## Decision
- A benchmark manifest defines in-sample, held-out and new-venue games.
- Methods and parameters are chosen on in-sample games only; held-out games are run once per frozen version.
- Every reported number states its evidence level: measured or by eye, in-sample or held-out.
- Only held-out measured results count toward a release's exit criteria.
- Negative results are recorded.

## Consequences
Progress claims are slower but trustworthy. Held-out games get "used up" and must be replaced over time.
