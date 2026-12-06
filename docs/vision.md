# CourtVision — vision, end goal and how progress is measured

Status: **draft, 2026-12-06.** The vision (section 1) is the user's. The structure, metrics and targets were
proposed by Claude. Every target marked *proposed* still needs the user's agreement.

Tasks, timeline and resources are in `docs/plan.md`.

## 1. Vision

CourtVision is an **intelligent assistant to the head coach**. Cameras around a basketball court record games
and practices. The system understands the game, finds patterns the staff might miss, and gives evidence-backed
recommendations for tactical, strategic and personnel decisions.

For every finding it should answer five questions:
1. What happened?
2. Why did it happen?
3. What patterns are emerging?
4. What could happen next?
5. What should the staff consider doing?

> The camera is only the data collection mechanism. The real product is the basketball intelligence
> generated from the data.

### Product principles (these apply to every layer)

1. **Evidence before advice.** Every insight shows its sample size, how strong the effect is, how confident
   the system is, and the clips that show it. No generic basketball advice.
2. **Explain the mechanism.** "Penetration from the right wing, because the weak-side help arrives late",
   not just "points in the paint are high".
3. **Unknown is better than wrong.** A missing identity or a withheld insight costs less than a wrong one,
   because wrong ones cost the coach's trust.
4. **Separate causes.** Do not call a decline "fatigue" before ruling out other explanations: opponent
   lineup, matchup, score margin, role change.
5. **Generalise.** The model is the FIBA court standard. Nothing is tuned per venue. Results on games the
   system was tuned on and on held-out games are always reported separately.
6. **Zero manual input per game** (user decision, 2026-12-06). The end state is **near real time**: live
   alerts. Until then, a report after the game is an acceptable intermediate step.

## 2. Architecture: six layers

Each layer only works as well as the layers below it. Weak perception caps everything above it.

| Layer | What it produces | Status |
|---|---|---|
| **L0 Capture** | Video: broadcast (now); own fixed cameras (vision) | RBL/OSN broadcasts, 4 games downloaded |
| **L1 Perception** | Court homography; player detection and tracks; team; identity (jersey → roster); ball; score/clock (from the score graphic in broadcasts) | court calibration mostly built; rest not started on RBL |
| **L2 Game understanding** | Possessions and phase (offence / defence / transition); ball handler; shots + outcome; passes; turnovers; rebounds; screens and pick-and-roll; drives; isolations; **who guards whom**; substitutions and lineups | not started |
| **L3 Analytics** | Movement stats (distance, speed, acceleration, zones); shot charts and hot/cold zones; points per possession by action, lineup and zone; defensive breakdown measures; per-stint performance curves | not started |
| **L4 Intelligence** | Insights with evidence; recommendations; rotation and fatigue models; opponent scouting; development suggestions; what-if simulation; the conversational assistant | not started |
| **L5 Product** | Head-coach dashboard; live alerts; practice mode | not started |

### Capabilities and the layers they need

| Vision capability | Needs from L1–L2 (beyond court + tracks) | Hardest dependency |
|---|---|---|
| E Tracking and movement analytics | identity; all 10 players continuously | players off-screen in broadcasts |
| C Player profiles, shot charts | identity, shots + outcome + location, turnovers | jersey numbers at 720p |
| J Lineup chemistry | substitutions / lineups, possession outcomes | knowing exactly who is on the floor |
| B Offensive intelligence | ball, passes, screens, pick-and-roll, possessions | action recognition |
| A Defensive intelligence | who guards whom, help positions, phase, drives | weak side often off-frame in broadcasts |
| D Fatigue and rotation | identity over full stints, speed and reaction measures, **many games per team** | data volume + ruling out other causes |
| F Opponent scouting | A + B on opponent footage | same as A/B |
| G/I Insights + AI assistant | everything above, stored as queryable data | insight correctness |
| K Real-time alerts | all of it, fast enough | speed (GPU) |
| L Practice intelligence | drill context, fixed camera | no broadcast exists for practice |
| M Development recommendations | C + A over time | needs longitudinal data |
| N What-if simulation | a validated possession-outcome model | data volume, validation |

**Broadcast vs own camera.** Broadcasts give a lot of footage now. But they cut away, show replays, and
frame the ball side, so weak-side defenders and off-ball players are often out of view. That limits E, A and
D most. A fixed wide camera sees all 10 players all the time and is the only option for practice. →
**Decision needed** (section 6).

## 3. Releases: the path to the end goal

Each release gives coaches something new. A release counts as **done** only when its metrics meet their
targets **on held-out games, measured against labels**, not when the code runs.

| Release | Builds | Coach gets | Capabilities |
|---|---|---|---|
| R0 Benchmark | labelled evaluation set + scoreboard script | nothing yet (it makes every number exact) | — |
| R1 Movement report | court (finish), player tracking, team, court positions | heatmaps, spacing, distance / speed per team | E (part) |
| R2 Player and shot profiles | identity, ball, shots, make/miss | shot charts, hot/cold zones, per-player movement | C, E |
| R3 Possessions and lineups | possessions, phase, substitutions, turnovers, rebounds | points per possession, lineup ratings, stint data | J, B (basics) |
| R4 Tactical recognition | screens / pick-and-roll, drives, isolations, matchups, help positions | offensive and defensive breakdowns with clips | A, B |
| R5 Intelligence v1 | insight engine + assistant over the game database | written, evidence-backed insights; Q&A | G, I, dashboard |
| R6 Rotation intelligence | per-stint decline models with other causes controlled | substitution timing and replacement suggestions | D |
| R7 Scouting and development | A/B on opponent film; player trends over time | opponent reports, development plans | F, M |
| R8 Live | streaming input, GPU, zero-touch | in-game alerts | K |
| R9 Practice | fixed-camera mode, drill segmentation | drill effectiveness, technical errors | L |
| R10 What-if | validated outcome model | scenario comparison with stated uncertainty | N |

Order rule: the format of the insights (R5) can be prototyped early on public play-by-play data, if RBL
publishes it. That would let coaches react to the output style before perception is finished.

## 4. Metrics and targets, by layer

### Overall progress: the capability scorecard

Every capability (A–N) and every layer component gets a **maturity level**:

| Level | Meaning |
|---|---|
| 0 | not started |
| 1 | prototype runs on sample footage |
| 2 | measured against labels on in-sample games |
| 3 | meets its target on held-out games **and** one new venue |
| 4 | used by a coach in a real game or practice and rated useful |

The scorecard is the single view of progress. Also tracked: **share of live-play seconds with full output**
for the top finished release. Multiplying through the layers means a weak layer shows up in this number.

### L1 Perception

| Component | Metric | Target *(proposed)* | Baseline (2026-12-06) |
|---|---|---|---|
| Court | live-play frames with an accepted homography | ≥ 95 % | all frames 77 % BK Arena / 47 % Petit Stade (most of the rest are not court views). Main-camera share by eye only. In-sample. |
| Court | error at lines not used in the fit, near / far side (median) | ≤ 10 cm / ≤ 25 cm | 2–5 cm / 11–17 cm (in-sample) |
| Court | wrong homography accepted | ≤ 0.5 % | lane detector 1.4 % (4/285). The tracker rejected or corrected 3 of the 4. |
| Players | on-court detection recall / precision | ≥ 95 % / ≥ 95 % | not measured on RBL (SportsMOT only) |
| Players | tracking HOTA / IDF1; ID switches per player-minute | ≥ 60 / ≥ 70; ≤ 0.2 | not measured |
| Positions | footpoint error, median / p90 | ≤ 0.5 m / ≤ 1.0 m | not measured |
| Team | track-level accuracy (A / B / referee) | ≥ 98 % | none |
| Identity | live-play player-seconds correctly identified; wrong identity shown | ≥ 90 %; ≤ 2 % | none |
| Ball | ball located in live-play frames where it is visible | ≥ 90 % | none |

### L2 Game understanding (against labelled games or official play-by-play)

| Event | Metric | Target *(proposed)* |
|---|---|---|
| Shots | recall / precision vs official field-goal attempts; make/miss accuracy; location error | ≥ 95 % / ≥ 95 %; ≥ 97 %; ≤ 1 m |
| Possessions | boundaries within ± 2 s | ≥ 90 % |
| Substitutions / lineups | share of live-play seconds with the correct five on the floor | ≥ 95 % |
| Turnovers, rebounds, passes | recall / precision | ≥ 85 % / ≥ 90 % |
| Pick-and-roll, drives, isolations | recall / precision vs labelled possessions | ≥ 80 % / ≥ 85 % |
| Who guards whom | correct assignment per player-second | ≥ 85 % |

### L3 Analytics

| Metric | Target *(proposed)* |
|---|---|
| Stats agree with official box score (points, field goals, rebounds, minutes) | within 3 % per game |
| Movement stats agree with hand-measured clips (distance, top speed) | within 5 % |

### L4 Intelligence: how to measure "good insight"

| Metric | How it is measured | Target *(proposed)* |
|---|---|---|
| Evidence coverage | share of insights carrying sample size, effect size, confidence and clips | 100 % |
| Correctness | coach / expert panel rates each insight (blind to its source) | ≥ 80 % rated correct |
| Usefulness | same panel: "would act on it" | ≥ 50 % |
| Persistence | the pattern still holds in the team's next held-out games | ≥ 70 % |
| Assistant accuracy | question set with answers computed directly from the database | ≥ 90 % correct |
| Unsupported claims | numbers or facts in answers that do not trace to a query | 0 |
| Fatigue model validity | predicted decline point holds on held-out games, with other causes controlled | better than a minutes-only baseline |
| What-if calibration | predictions vs what actually happened when the change was made | stated intervals hold at their stated rate |

### L5 Product

| Metric | Target *(proposed)* |
|---|---|
| Human actions per game | 0 |
| Latency, play → alert (R8) | ≤ 2 min; throughput ≥ 1× real time |
| Coach adoption | ≥ 1 RBL coaching staff uses it across a run of games and keeps using it |

### Rules for evidence

Every reported number is labelled with how it was obtained:
- *measured* (against labels) or *by eye* (a person looked at a sample);
- *in-sample* or *held-out*.

Only held-out, measured numbers move a component to level 3. Results go into one scoreboard,
`results/scoreboard.md` (built in R0), which holds value, held-out value, date and commit.

## 5. Where we are (2026-12-06)

| Item | Level |
|---|---|
| Court calibration (L1) | **between 1 and 2**: lane corners measured against labels (in-sample and held-out); tracker coverage by eye; tracker not run on held-out games |
| Player detection and tracking (L1) | 1 on SportsMOT, **0 on RBL** |
| All of L2–L5, all capabilities A–N | 0 |

Next, in this order:
1. **R0 Benchmark.** Coverage figures today are "by eye, ± a few", so small gains cannot be told apart from noise.
2. **Finish court calibration.** Held-out check of the tracker, and starting the court fit from mid-court views.
3. **Player tracking + team + positions on RBL.** That completes R1, the first output a coach can see.

This is a multi-year roadmap. R1–R3 are the foundation. The intelligence layer, which is what makes
CourtVision different, depends on them being accurate.

## 6. Open decisions

| Decision | Why it matters | Recommendation |
|---|---|---|
| **Camera source for the product** | Broadcasts lose off-ball players, which hurts defence, fatigue and movement analysis; practice has no broadcast | Develop on broadcasts now (available, plentiful); plan a fixed wide camera with one partner team for the product |
| **Partner team** | Correctness and usefulness ratings, fatigue models and development tracking need one team's coaches and many of their games | Find one RBL team early, before R5 |
| **Roster as input** | With zero manual input and no roster, identity is a jersey number only | Allow a roster fetched from public league data |
| **Official stats** | Box scores or play-by-play would give ground truth for shots, lineups and possessions at no labelling cost | Check whether RBL / FIBA LiveStats publishes them |
| **Targets** | All targets above are proposals | Review them; change any that do not match what coaches need |
| **Hardware** | Real time needs a GPU; the dev machine is a 7.6 GB CPU laptop | Decide by R8; use Kaggle for model work until then |
