# CourtVision — development plan and what it needs

Sprint-level planning is in `docs/project/work_plan.md`. Companion to `docs/vision.md`, which holds the goal, layers, releases (R0–R10), metrics and targets. This doc
is the **how and when**: tasks, exit criteria, resources, and who does what.

Status: draft, 2026-12-06. Dates assume **one developer working part time (about 10–15 h/week)**, with
Claude writing most of the code. More or fewer hours move the dates roughly in proportion. Each release's
exit criteria are the targets in `vision.md` §4: met on **held-out** games and **measured against labels**.

## Roles

| Who | Does |
|---|---|
| You (owner) | decisions, labelling, finding footage, contact with coaches and the league, reviewing results by eye |
| Claude | code, evaluation scripts, experiments, docs, honest reporting of results |
| Basketball expert (to find; a coach or experienced player) | labels tactical actions (R4); rates insights (R5+); checks that outputs make basketball sense |
| Partner team (needed by about 2027-04; not a blocker before then) | pilot users; the coach's intended schemes; access to their games (later practices); feedback on usefulness |
| Second labeller (optional, part time) | doubles labelling speed; agreement between two labellers shows how reliable the labels are |

## Phase 1 — Foundation (Dec 2026 – Apr 2027)

### 1.1 R0 Benchmark, part 1: court and shot types (2–3 weeks)

| # | Task | Who | Output |
|---|---|---|---|
| 1 | Choose benchmark games: the 2 in-sample games + the 2 held-out games we already have + **1 game at a venue never seen** (not BK Arena or Petit Stade) | you pick, Claude downloads | `courtvision_data/rbl_newvenue/`; list in a benchmark manifest |
| 2 | Shot-type labelling tool: mark the time ranges of live main-camera play / other camera / replay / break, rather than labelling frame by frame | Claude | one HTML page, like the existing lane-annotation tool |
| 3 | Label shot types on a 10-min window of each of the 5 games (about 30–45 min per game) | you | `benchmark/shot_types/*.json` |
| 4 | Scoreboard script: runs the evaluations and writes `results/scoreboard.md` (value, in-sample/held-out, measured/by eye, date, commit) | Claude | `scripts/scoreboard.py` |
| 5 | Check whether RBL / FIBA LiveStats publish box scores or play-by-play for these games | you (about 1 h) | yes/no + links → decides how much labelling R2–R3 need |

**Exit:** court coverage is reported exactly, as a share of labelled live-play frames, for all 5 games.

### 1.2 Finish court calibration (2–4 weeks)

| # | Task | Output |
|---|---|---|
| 1 | Run the tracker on the held-out games and the new venue; report with no retuning | held-out numbers in the scoreboard |
| 2 | Full-court initialisation from mid-court features (centre circle + sidelines + centre line), for shots that never show a lane | `court_tracker` re-initialises without a lane |
| 3 | Measure and reduce wrong homographies, then fix the acceptance thresholds using **in-sample games only** | false-acceptance rate |
| 4 | Single-pass mode (no 60 s cold-start chunks) and a memory budget that fits 7.6 GB | runs a full game end to end |

**Exit:** court calibration at level 3 (`vision.md` §4): ≥ 95 % of live-play frames, errors within target,
on held-out games and the new venue.

### 1.3 R1 Movement report (1–2 months)

| # | Task | Output |
|---|---|---|
| 1 | Bring player detection to RBL: run the existing `best.pt` (SportsMOT) on RBL frames and measure it | baseline recall/precision |
| 2 | Label player boxes: about 300 frames per benchmark game, pre-labelled by the model and corrected by you, with classes player / referee / other (bench, crowd) | `benchmark/players/` (about 1,500 frames) |
| 3 | Fine-tune the detector on RBL training games (**never the benchmark games**) | RBL detector weights |
| 4 | Tracking (ByteTrack, already in `tracking.py`; try BoT-SORT) with camera motion taken from the court homography | tracks + HOTA/IDF1 |
| 5 | Team assignment, automatic and with no colour settings: cluster per game on appearance features (jersey crops); referees as a third group | team per track |
| 6 | Court positions: footpoint → homography → metres; smoothing; label about 200 footpoints for the error check | positions table |
| 7 | **Game data store:** one file per game holding frames, tracks, positions and teams (Parquet + DuckDB proposed); every later layer reads from it | `courtvision/store.py` |
| 8 | First coach output: heatmaps, spacing, distance and speed per team, as an HTML report per game | `scripts/game_report.py` |

**Exit:** R1 metrics met on held-out games; one full game processed from video to report with no manual steps.

## Phase 2 — Game data (Apr – Sep 2027, during the RBL season)

| Release | Main tasks | Labels needed | Key choices to make then |
|---|---|---|---|
| **R2** Identity, ball, shots (2–4 mo) | jersey number reading on player crops, combined over a whole track; roster matching; ball detector (small object, needs a higher input resolution); shot detection + make/miss (ball near the rim + score change read from the score graphic) | about 3,000 jersey crops with numbers; ball boxes on about 1,000 frames; shots from official play-by-play if available | jersey reader: fine-tuned text-recognition model vs a classifier; ball: a separate detector vs a multi-class one |
| **R3** Possessions, lineups (1–2 mo) | possession and phase from ball + team positions; substitutions from identity; turnovers, rebounds; points per possession by lineup | play-by-play (official or labelled on 2 games) | — |
| **R5-lite** first insights | insight format + evidence (sample, effect, clips) on shot and lineup data; review with the partner team | coach feedback | insight engine: statistical rules first, LLM only for writing the text |

**Pilot:** run R1–R3 on the partner team's games during the 2027 season; their feedback decides what R4–R5 focus on.
**Exit:** R2–R3 metrics on held-out games; the partner team gets a report after every game.

## Phase 3 — Tactics and intelligence (Oct 2027 – Mar 2028)

| Release | Main tasks | Needs |
|---|---|---|
| **R4** Tactical recognition (3–6 mo, research) | action recognition from tracks (pick-and-roll, drives, isolations, help rotations); who-guards-whom; defensive breakdown measures | **expert labels**: about 500 possessions tagged with their actions |
| **R5** Intelligence + assistant (2–3 mo) | insight engine (pattern found → statistical check → mechanism explained → recommendation); assistant that answers by querying the game database, never from memory; dashboard | blind correctness ratings from experts; a question set with known answers |

## Phase 4 — Data across games (2028 season)

- **R6 rotation and fatigue:** per-stint models over a full season of one team (about 20+ games). Must
  control for opponent, matchup and score margin. Baseline to beat: minutes played alone.
- **R7 scouting and development:** R4–R5 run on opponent footage; player trends over time.

## Phase 5 — Live, practice, what-if (late 2028 – 2029)

- **R8 live:** stream input, GPU inference, alerts within 2 min.
- **R9 practice:** own fixed camera, drill segmentation.
- **R10 what-if:** outcome model validated on past games.

## What we need

### Data

| Item | Have | Need | When |
|---|---|---|---|
| RBL game videos | 4 (2 in-sample, 2 held-out), 5.2 GB local | +1 new venue (R0); +6–10 training games (R1); the partner team's full season (R6) | now / Jan 2027 / 2027–28 |
| Shot-type labels | 0 | 5 games × 10 min | R0 |
| Player box labels | 0 on RBL | about 1,500 benchmark + about 2,000 training frames | R1 |
| Jersey crops with numbers | 0 | about 3,000 | R2 |
| Ball boxes | 0 | about 1,000 frames | R2 |
| Official box scores / play-by-play | unknown | for every benchmark game | check now |
| Team rosters | none | per team per season | R2 |
| Tactical action labels | 0 | about 500 possessions (expert) | R4 |
| Own fixed-camera footage | none | a partner venue | R9 (earlier if R4 needs off-ball players) |

**Labelling time for you, rough estimate:** R0 about 4 h; R1 about 10–15 h (model pre-labels cut this a
lot); R2 about 10 h without official play-by-play, about 4 h with it. Total about 25–30 h through phase 2.

### Compute and storage

| Item | Have | Need | When |
|---|---|---|---|
| Dev machine | CPU laptop, 7.6 GB RAM, 119 GB free disk | enough for court work; memory limits parallel runs | — |
| GPU for training | Kaggle (free weekly GPU quota) | enough through phase 2 | R1–R3 |
| Local inference stack | torch / ultralytics **not installed locally**; `best.pt` only on Kaggle | install a CPU torch locally for small checks, or keep player models on Kaggle | R1 start |
| Storage | 119 GB free | a season of 720p games is about 50–100 GB, plus the game data stores | 2027 season |
| GPU for live | none | a dedicated or rented GPU | R8 |

### Software and tools (proposed, chosen when each release starts)

| Need | Proposed | Why |
|---|---|---|
| Detection | Ultralytics YOLO (already used) | already in the pipeline |
| Tracking | ByteTrack (in place) / BoT-SORT | already in the pipeline |
| Labelling | our own one-page HTML tools for simple labels; CVAT or Roboflow for boxes, with model pre-labels | the existing tool pattern works; boxes need a proper tool |
| Team clustering | appearance features + clustering per game | no colour settings per venue |
| Game data store | Parquet + DuckDB | single file per game, fast queries, no server |
| Insight text + assistant | Claude API; numbers come only from database queries, the model only writes the text | evidence rule: no unsupported claims |
| Dashboard | a static HTML report first; a web app at R5 | simplest thing coaches can open |

### People and partners

| Need | By when | Why |
|---|---|---|
| Partner RBL team | 2027-04 | pilot in the 2027 season; data for rotation models in the 2028 season |
| Basketball expert | 2027-09 (R4) | action labels, insight ratings |
| Permission to use OSN footage for a product | before pilot | the footage is on YouTube, but using it in a product needs OSN's or the league's agreement |

### Money (rough estimates, not quotes)

- **Phase 1–2:** close to zero (free Kaggle GPU, free tools, Claude API costs are small at this stage).
- **Phase 3:** a Claude API budget for the assistant; maybe a paid labelling tool.
- **Phase 4–5:** a camera setup for the partner venue; a GPU for live analysis, rented or bought; hosting
  for the dashboard. Price these when the camera decision is made.

## Next 4 weeks (Dec 2026)

| Week | Claude | You |
|---|---|---|
| 1 | shot-type labelling tool; benchmark manifest; scoreboard skeleton | pick a new-venue game; check for official box scores |
| 2 | tracker run on held-out games + new venue (report only) | label shot types (5 × 10 min, about 4 h) |
| 3 | scoreboard with exact coverage; start full-court initialisation | review the scoreboard; decide on the camera question |
| 4 | full-court initialisation + evaluation | start looking for a partner team |

## Risks and fallbacks

| Risk | Fallback |
|---|---|
| Jersey numbers unreadable at 720p | show "unknown" rather than guess; carry a number seen once across the whole track; higher-resolution sources; own camera |
| Action recognition (R4) too weak on broadcasts | own wide camera; start with fewer actions (pick-and-roll, drives) |
| No partner team | build on public footage; delay R6 by a season |
| Kaggle quota or local RAM too small | rent a cloud GPU for training runs only |
| Footage rights | ask OSN / the league early; a partner team's own camera avoids the issue |
