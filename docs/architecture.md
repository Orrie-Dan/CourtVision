# CourtVision — software architecture

Status: draft v0.1, 2026-12-06. Describes the **target** architecture for the end goal in `vision.md`, and how
the code that exists today fits into it. Decisions are recorded as ADRs in `docs/adr/`. Requirements that
this architecture must meet are in `requirements.md` (FR-* / NFR-* identifiers below refer to it).

## 1. Architectural drivers

| Driver | Source | Consequence for the design |
|---|---|---|
| Zero manual input per game | NFR-OPS-01 | every stage runs automatically and reports its own confidence; no per-venue or per-game settings |
| Unknown is better than wrong | NFR-TRU-01 | every record carries a status and confidence; layers above must handle "unknown" |
| Evidence-backed insights | NFR-EXP-01 | insights keep links to the data rows and clips they come from (provenance all the way down) |
| Near real time (end state) | NFR-PERF-03 | stages work on a moving window, not on whole-game passes only; latency budget per stage (§7) |
| Generalise to any FIBA court | NFR-GEN-01 | the court model is the FIBA standard; parameters are fixed by in-sample work and checked on held-out games |
| Research-heavy, changing methods | — | stages are swappable behind stable data contracts; every stage can be evaluated on its own |
| One developer, small budget | constraints | simple file-based storage, batch first, no servers until the dashboard needs one |

## 2. System context

```
                         ┌───────────────────────────────┐
  Head coach / staff ───▶│                               │◀── Video sources
  (dashboard, assistant, │                               │    • OSN broadcasts (YouTube) — now
   reports, live alerts) │          CourtVision          │    • own fixed camera(s) — later
                         │                               │
  Developer / labeller ─▶│                               │◀── League data (rosters, box scores,
  (evaluation, labels)   │                               │    play-by-play) — if available
                         └──────────────┬────────────────┘
                                        │
                     ┌──────────────────┴─────────────────┐
                     ▼                                    ▼
             LLM API (Claude) —                  GPU compute (Kaggle now;
             writing insight text and            cloud / own GPU for live)
             answering questions
```

## 3. Containers (main building blocks)

```
 ┌───────────┐   ┌──────────────────────────── Processing pipeline ─────────────────────────────┐
 │  Ingest   │──▶│  L1 Perception  ──▶  L2 Game understanding  ──▶  L3 Analytics (per game)      │
 │ (file,    │   │  court, players,     possessions, shots,          movement, shots, lineups    │
 │  URL,     │   │  team, identity,     events, matchups, lineups                                │
 │  stream)  │   └──────┬───────────────────────┬──────────────────────────┬──────────────────────┘
 └───────────┘          ▼                       ▼                          ▼
              ┌─────────────────────────── Game data store ──────────────────────────────┐
              │ per-game tables (Parquet) + catalog (DuckDB) + clip index + model registry│
              └────────────┬─────────────────────────────────────┬──────────────────────┘
                           ▼                                     ▼
              ┌──────────────────────────┐          ┌────────────────────────────┐
              │ L3 Analytics (cross-game)│─────────▶│ L4 Intelligence            │
              │ profiles, trends, stints │          │ insight engine, rotation,  │
              └──────────────────────────┘          │ scouting, what-if, assistant│
                                                    └─────────────┬──────────────┘
                                                                  ▼
                                                    ┌────────────────────────────┐
                                                    │ L5 Delivery: dashboard,    │
                                                    │ reports, live alerts       │
                                                    └────────────────────────────┘

 Cross-cutting: Evaluation harness (benchmark + scoreboard) · Labelling tools · Orchestrator · Config · Logging
```

| Container | Responsibility | Release | Today |
|---|---|---|---|
| Ingest | get the video (file / YouTube / stream); decode at the analysis rate; split it into camera shots; label each shot as live main camera / other / replay | R0–R1 (file), R8 (stream), R9 (fixed camera) | `rbl/video.py` (frame sampling); shot cut by histogram inside `court_tracker.py` |
| L1 Perception | per-frame court homography; player and referee detection; tracks; team; identity; ball; score and clock from the broadcast graphic | R1–R2 | court: built (see §4); players: SportsMOT prototype only |
| L2 Game understanding | events and states from L1 output: possessions, phase, shots, makes, passes, turnovers, rebounds, screens, drives, isolations, who guards whom, substitutions, lineups, stints | R2–R4 | none |
| L3 Analytics | metrics per game and across games: movement, shot charts, points per possession by context, lineups, per-stint curves, player and opponent profiles | R1–R7 | none |
| L4 Intelligence | insight engine, recommendations, rotation and fatigue models, scouting, development, what-if, conversational assistant | R5–R10 | none |
| L5 Delivery | static HTML reports (R1–R3), web dashboard (R5+), live alerts (R8) | R1+ | overlays and contact sheets for development only |
| Game data store | versioned per-game tables, catalog across games, clip index, model registry | R1 | CSV results under `results/` |
| Evaluation harness | benchmark manifest, labels, evaluation scripts, scoreboard | R0 | `scripts/rbl_*_eval.py`, `rbl_mapping_check.py`, `rbl_track_check.py` |
| Labelling tools | one-page HTML labelling tools; external box-labelling tool | R0+ | `rbl/annotate.py` (lane corners) |
| Orchestrator | runs the stages for a game, skips stages whose inputs, code and parameters are unchanged, retries failures | R1 (batch), R8 (live) | scripts with `multiprocessing.Pool` |

## 4. L1 Perception — components

```
 frame ─▶ Graphics mask ─▶ Floor / white-line masks ─▶ Court tracker ───────────────▶ H(t), status, confidence
          (overlays.py)    (line_lane_detect.py)      (court_tracker.py)
                                                       ├─ init: lane detector (line_lane_detect.detect_lanes)
                                                       ├─ init: full-court init (planned)
                                                       ├─ prior: camera motion (ORB + RANSAC)
                                                       ├─ refine: whole FIBA court (fiba_court.full_court_lines)
                                                       └─ backward fill (≤ 300 frames)
 frame ─▶ Player detector ─▶ Multi-object tracker ─▶ Footpoints ─▶ × H(t) ─▶ court positions (m)
          (YOLO)             (ByteTrack; tracking.py)
                              ├─▶ Team clustering (appearance per game)
                              └─▶ Jersey reader ─▶ track-level vote ─▶ roster match ─▶ identity / unknown
 frame ─▶ Ball detector ─▶ ball track (image) ─▶ height-aware court position (shots only)
 frame ─▶ Score-graphic reader ─▶ score, clock, period (check for shots and game state)
```

### Existing modules and their place

| Module | Role in target architecture | State |
|---|---|---|
| `fiba_court.py` | court model (single source of court geometry) | keep |
| `overlays.py` | graphics mask per video | keep |
| `line_lane_detect.py` | floor and line masks; lane detector used to initialise the court tracker | keep |
| `court_tracker.py` | court calibration for every frame | keep; add full-court init |
| `geometry.py`, `homography.py` | shared geometry | keep |
| `tracking.py` | YOLO + ByteTrack wrapper, footpoints | keep, extend to RBL |
| `rbl/video.py`, `rbl/annotate.py` | ingest, labelling | keep; generalise names later |
| `motion.py` | camera motion (ORB + RANSAC), used by the court tracker's prior | keep |
| `rbl/lane_detect.py`, `rbl/venues.py` | colour lane detector with per-venue settings | **legacy** (breaks ADR-0002); keep for reference only |
| `lane.py`, `propagation.py`, `gating.py`, `annotations.py`, `court_mask.py`, `data.py`, `config.py` | Phase 3 SportsMOT pipeline | **legacy**; keep for the notebook, not used by new stages |

Restructuring the package into layer subpackages (`courtvision/perception/…`, `courtvision/events/…`) is
deferred until R1 adds the player stages, so existing code is not moved for its own sake.

## 5. Data model

### 5.1 Entities

| Entity | Key fields | Produced by |
|---|---|---|
| Venue | venue_id, name | catalog |
| Team, Player, Roster | team_id; player_id, name, number; season, team, player | league data / manual-free import |
| Game | game_id, date, venue, home/away team, video ids | ingest |
| Video | video_id, source (broadcast / fixed), fps, resolution, hash | ingest |
| CameraShot | game_id, start_t, end_t, kind (live_main / other / replay / break), confidence | ingest |
| FrameCalibration | game_id, t, H (3×3), status (detected / tracked / tracked_back / none), confidence | court tracker |
| Detection | game_id, t, box, class, score | player detector |
| Track | track_id, game_id, t_start, t_end | tracker |
| TrackLabel | track_id, team (A / B / ref / unknown), player_id or unknown, confidence | team, identity |
| Position | game_id, t, track_id, x_m, y_m, speed, confidence | positions |
| Ball | game_id, t, image xy, court xy (when known), held_by | ball |
| GameState | game_id, t, score_home, score_away, clock, period | score-graphic reader |
| Event | event_id, game_id, t, type (shot, make, pass, turnover, rebound, screen, drive, iso, sub…), actors, location, confidence, source frames | L2 |
| Possession | poss_id, game_id, t_start, t_end, team, phase, outcome, points, lineup ids | L2 |
| Stint / Lineup | game_id, player or five, t_on, t_off | L2 |
| Metric | scope (player / lineup / team / game / season), name, value, n, interval | L3 |
| Insight | insight_id, scope, claim, mechanism, recommendation, statistics (n, effect, interval, test), evidence (row ids, clip ids), status (candidate / shown / dismissed), feedback | L4 |
| Feedback | insight_id, user, rating (correct / useful), comment | L5 |

### 5.2 Conventions

- **Time:** the game's video time in seconds, plus a frame index. The game clock, from the score graphic, is
  a separate field. They do not map one to one: the clock stops, and replays are cut in.
- **Court coordinates:** metres, in the FIBA court frame defined in `fiba_court.py`. That file is the only
  place court geometry is defined.
- **Every derived row** carries `status` and `confidence`, plus provenance: stage, code version (git commit),
  parameter hash, input data version.
- **Unknown values are explicit:** `unknown`, never a guessed default.

### 5.3 Storage (ADR-0006, proposed)

- One folder per game: `store/<game_id>/<stage>.parquet` + `manifest.json` (stage versions and hashes).
- A DuckDB catalog over all games, for queries across games (analytics, assistant).
- Clips are not copied. They are referenced as (video_id, t_start, t_end) and cut when needed.
- Large video files stay outside git (as today: `courtvision_data/`).

## 6. Stage contract

Every pipeline stage follows the same rules, so stages can be swapped and evaluated separately:

1. **Inputs:** named tables from the store (and frames). **Output:** one table with a fixed schema version.
2. **Deterministic:** the same inputs, code and parameters give the same output.
3. **Fingerprinted:** output is keyed by (game, stage, git commit, parameter hash, input hashes). The
   orchestrator skips a stage when nothing changed.
4. **Fails loudly:** a failed read or decode is an error, never a silently shorter output (this lesson came
   from the tracking check on 2026-11-30).
5. **Two modes:** batch over a whole game, and windowed (streaming) with a bounded look-back, so the same
   logic serves R8.
6. **Evaluated:** each stage has an evaluation script that writes its metrics into the scoreboard.

## 7. Runtime views

| Mode | Where | Flow | Release |
|---|---|---|---|
| **Development and evaluation** | laptop (CPU, 7.6 GB) + Kaggle GPU | scripts over benchmark windows; scoreboard | now |
| **Batch after the game** | Kaggle / cloud GPU job | ingest a whole game → all stages → store → report | R1–R7 |
| **Live** | GPU machine at or near the game, stream in | windowed stages; alerts | R8 |
| **Practice** | fixed camera at the partner venue | same pipeline, with a drill segmentation stage instead of game state | R9 |

### Live latency budget (proposed, NFR-PERF-03: ≤ 2 min from play to alert)

| Step | Budget |
|---|---|
| Stream ingest + decode | ≤ 10 s |
| L1 perception at 5 fps (≤ 0.2 s per frame of compute, at ≥ 1× real time) | runs in step with the stream |
| Court backward fill look-back | ≤ 60 s (300 frames) |
| L2 events (needs the end of a possession) | ≤ 30 s after the possession ends |
| L3/L4 alert rules | ≤ 10 s |
| Delivery | ≤ 5 s |

## 8. Intelligence layer design (L4)

```
 store ─▶ Pattern miners ─▶ Statistical check ─▶ Mechanism ─▶ Recommendation ─▶ Text writer ─▶ Verifier ─▶ Insight
          (zones, actions,   (enough samples,    (link to L2   (rule / playbook  (LLM; numbers   (every number
           lineups, stints)   effect size,        events: e.g.  templates; later  are inserted    and claim matches
                              multiple-testing    late help     learned)          from data)      a query result)
                              control, holds in   rotation)
                              later games)
```

- **Numbers never come from the language model.** The LLM writes sentences around values taken from
  queries, and a verifier checks every number and claim against the evidence before an insight is shown
  (ADR-0007).
- **Withholding:** a candidate that fails the statistical check is stored but not shown. "Not enough data
  yet" is an allowed answer.
- **Fatigue and rotation:** per-player performance measured against time in the current stint, with other
  causes modelled as covariates: opponent lineup, matchup, score margin, foul trouble, game time. Shown only
  if it beats a minutes-only baseline on later games.
- **Assistant:** an LLM with tools: query the store (read-only SQL over the documented schema), fetch clips,
  call metric functions. Answers cite the query results. It answers "not enough data" when the data does
  not support an answer.
- **What-if:** a possession-outcome model trained on past games. Outputs come with intervals and their
  validation, never as certain outcomes.

## 9. Cross-cutting concerns

| Concern | Approach |
|---|---|
| Configuration | parameters in code dataclasses (`TrackParams`, `LineLaneParams`), fixed in-sample; **no venue or game keys allowed in parameters** (ADR-0002) |
| Evaluation | benchmark manifest (games, windows, splits: in-sample / held-out / new venue) + labels + scoreboard (ADR-0003) |
| Observability | per-stage logs, timings and counts in the manifest; contact sheets for checks by eye |
| Security | dashboard login; each team sees only its own data plus its scouting of opponents; API keys from environment variables, never committed |
| Privacy | player performance and fatigue data are personal data: minimise what is stored, retention rules, consent through the partner team; comply with Rwanda's data protection law (Law No 058/2021) |
| Reproducibility | git commit + parameter hash + data manifest for every result; models registered with their training-data manifest |
| Error handling | errors are raised, not hidden; per-frame "none" status instead of guesses |

## 10. Technology choices

| Area | Choice | Status |
|---|---|---|
| Language | Python 3 | in use |
| Vision | OpenCV, NumPy | in use |
| Detection / tracking | Ultralytics YOLO, ByteTrack (`trackers`) | in use (SportsMOT) |
| Data | pandas now; Parquet + DuckDB | proposed (ADR-0006) |
| Training compute | Kaggle GPU | in use |
| LLM | Claude API (current model family) | proposed (ADR-0007) |
| Reports / dashboard | static HTML → web app (to be chosen at R5) | open |
| Tests | pytest, synthetic fixtures, no video needed | in use |
| CI | GitHub Actions running the unit tests | proposed |

## 11. ADR index

| ADR | Title | Status |
|---|---|---|
| 0001 | Record architecture decisions | accepted |
| 0002 | FIBA court model; no per-venue or per-game settings | accepted |
| 0003 | Evaluation discipline: held-out games and evidence levels | accepted |
| 0004 | Broadcast footage for development; product camera undecided | proposed |
| 0005 | Court calibration: line-based lane initialisation + full-court tracker | accepted |
| 0006 | Per-game Parquet store with a DuckDB catalog | proposed |
| 0007 | LLM writes language only; all numbers come from queries | proposed |
