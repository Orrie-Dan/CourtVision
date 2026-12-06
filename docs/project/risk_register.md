# CourtVision — risk register

Reviewed monthly (`../sdlc.md` §8). L = likelihood, I = impact (1 low – 3 high). Score = L × I.

| ID | Risk | L | I | Score | Owner | Mitigation | Trigger / early sign | Status |
|---|---|---|---|---|---|---|---|---|
| RK-01 | Jersey numbers unreadable at 720p, so identity misses its target | 3 | 3 | 9 | Claude | vote over whole tracks; "unknown" rather than wrong; roster constraints; own camera at higher resolution | E2.1 spike < 70 % readable | open |
| RK-02 | Broadcast framing hides off-ball players, limiting defence, fatigue and movement analysis | 3 | 3 | 9 | owner | decide camera early (D0.1); fixed wide camera with partner team | R1: < 8 of 10 players visible in many live-play frames | open |
| RK-03 | No partner team found | 2 | 3 | 6 | owner | start contacts in S6; former coach as a stand-in for ratings; scouting value works on public footage | no agreement by 2027-04 | open |
| RK-04 | Footage rights not granted for product use | 2 | 3 | 6 | owner | ask OSN / league early (S1.9.1); partner team's own camera | refusal or no reply by pilot | open |
| RK-05 | Action recognition (R4) too weak to support tactical insights | 2 | 3 | 6 | Claude | start with pick-and-roll and drives; expert labels; own camera | R4 spike below 60 % recall | open |
| RK-06 | Owner time for labelling is less than planned | 2 | 2 | 4 | owner | model pre-labels; official play-by-play; second labeller | labelling jobs slip > 1 sprint | open |
| RK-07 | Dev machine (7.6 GB RAM) or Kaggle quota too small | 2 | 2 | 4 | Claude | single-pass streaming design; memory budget per stage; rented GPU for training only | out-of-memory runs; quota exhausted | open (occurred once, 2026-11-30) |
| RK-08 | Overfitting to in-sample games / venues | 2 | 3 | 6 | Claude | held-out protocol (ADR-0003); new-venue rule; no venue keys | held-out much worse than in-sample | open |
| RK-09 | Insights are statistically weak or misleading, and coaches lose trust | 2 | 3 | 6 | Claude | statistical checks, withholding, verifier, blind expert ratings | expert correctness < 80 % | open |
| RK-10 | Privacy breach or misuse of player performance / fatigue data | 1 | 3 | 3 | owner | access control, data minimisation, consent, Rwanda data-protection compliance | — | open |
| RK-11 | Live mode too slow or expensive | 2 | 2 | 4 | Claude | design stages for windowed operation now; measure cost per game early | > 5× slower than real time at R7 | open |
| RK-12 | Scope too large for one part-time developer | 3 | 2 | 6 | owner | releases deliver value on their own; re-plan at every gate; drop C-priority items first | two consecutive milestones slip | open |
