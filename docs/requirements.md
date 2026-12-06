# CourtVision — software requirements specification (SRS)

Status: draft v0.1, 2026-12-06. Loosely follows ISO/IEC/IEEE 29148. Sources: the user's product vision
(`vision.md` §1) and decisions of 2026-12-06. Targets marked *(proposed)* are not yet agreed by the owner.
Changes are recorded in §8.

## 1. Introduction

**Purpose.** This document defines what CourtVision must do (functional requirements, FR) and how well
(non-functional requirements, NFR), so that design, planning and acceptance can be checked against it.

**Scope.** CourtVision turns basketball video into evidence-backed coaching intelligence:
- perception (court, players, ball);
- game understanding (events, possessions);
- analytics;
- insights and recommendations;
- a coach dashboard with an assistant.

Out of scope for now:
- broadcast graphics for TV;
- betting or fan products;
- FIBA tournament broadcasts (ADR-0002).

**Definitions.**

| Term | Meaning |
|---|---|
| Live play | game clock running, main (wide) camera view |
| Held-out game | a game never used to choose methods or parameters |
| Insight | a statement about the team, a player or an opponent, with statistical support, evidence clips, an explanation and optionally a recommendation |
| Unknown | an explicit value meaning "the system is not confident"; shown instead of a guess |
| Release (R0–R10) | an increment of the product, defined in `vision.md` §3 |

**Related documents:**
- `vision.md`: goal, metrics, targets.
- `architecture.md`: design.
- `sdlc.md`: process.
- `project/work_plan.md`: work planning.

## 2. Overall description

### 2.1 Stakeholders and user classes

| User class | Needs | Uses |
|---|---|---|
| Head coach (primary) | tactical, strategic and personnel decisions; quick answers | dashboard, assistant, live alerts |
| Assistant coach / analyst | detailed breakdowns, clips, scouting preparation | dashboard, reports, exports |
| Player (later, optional) | own profile and development plan | read-only profile view |
| Team management | confidence in the tool; data protection | — |
| Developer / operator | run, evaluate and maintain the system | pipeline, scoreboard |
| Labeller / expert | create ground truth; rate insights | labelling tools, rating page |
| League / broadcaster (OSN) | footage rights | — |

### 2.2 Operating environment

- **Input:** 720p OSN broadcasts at about 25–30 fps (now). Later: fixed cameras at a partner venue, and live streams.
- **Development:** Windows laptop (CPU, 7.6 GB RAM) and Kaggle GPU. Later: a cloud or own GPU for live use.
- **Users:** a web browser on a laptop, tablet or phone at the bench.

### 2.3 Constraints

| ID | Constraint |
|---|---|
| C-01 | No manual input per game (owner decision, 2026-12-06) |
| C-02 | Court model is the FIBA standard; no per-venue or per-game settings (ADR-0002) |
| C-03 | One part-time developer; budget close to zero through phase 2 |
| C-04 | Footage use in a product needs permission from OSN, the league or the team |
| C-05 | Player data is personal data: Rwanda Law No 058/2021 on the protection of personal data and privacy |

### 2.4 Assumptions and dependencies

| ID | Assumption | If wrong |
|---|---|---|
| A-01 | RBL games are broadcast on YouTube by OSN at 720p or better | fewer games; own camera needed sooner |
| A-02 | Team rosters with jersey numbers can be obtained without per-game manual work | identity limited to jersey numbers |
| A-03 | A partner team can be found by about 2027-04 | rotation, practice and insight validation slip a season |
| A-04 | Official box scores or play-by-play may exist (unchecked) | more labelling for shots and possessions |

## 3. Functional requirements

Format: ID · requirement · priority (M = must for the end goal, S = should, C = could) · release · acceptance
(metric in `vision.md` §4 or a check stated here).

### 3.1 Ingest (ING)

| ID | Requirement | Pri | Rel | Acceptance |
|---|---|---|---|---|
| FR-ING-01 | The system shall accept a game video file and process it with no further input | M | R1 | full game processed end to end with zero human actions |
| FR-ING-02 | The system shall accept a video URL (YouTube) and download it | S | R1 | as FR-ING-01 from a URL |
| FR-ING-03 | The system shall accept a live stream | M | R8 | latency NFR-PERF-03 |
| FR-ING-04 | The system shall accept footage from fixed court cameras | M | R9 | practice session processed |
| FR-ING-05 | The system shall split the video into camera shots and classify each one as live main camera, other camera, replay or break | M | R0–R1 | shot-type accuracy ≥ 95 % of seconds *(proposed)* |
| FR-ING-06 | The system shall find broadcast graphics automatically for each video and exclude them | M | done | in place (`overlays.py`) |

### 3.2 Perception (PER)

| ID | Requirement | Pri | Rel | Acceptance |
|---|---|---|---|---|
| FR-PER-01 | Estimate the image-to-court homography for every live-play frame, with status and confidence | M | R1 | vision §4 L1 Court |
| FR-PER-02 | Report "no homography" rather than a wrong one | M | R1 | wrong acceptance ≤ 0.5 % |
| FR-PER-03 | Detect players and referees in every live-play frame | M | R1 | recall / precision ≥ 95 % |
| FR-PER-04 | Track each player over time with a stable track id | M | R1 | HOTA ≥ 60, IDF1 ≥ 70 |
| FR-PER-05 | Map each player's floor contact point to court metres | M | R1 | footpoint error ≤ 0.5 m median |
| FR-PER-06 | Assign each track to team A, team B or referee, automatically per game | M | R1 | ≥ 98 % |
| FR-PER-07 | Identify players by jersey number matched to the roster, or report unknown | M | R2 | ≥ 90 % correct, ≤ 2 % wrong |
| FR-PER-08 | Detect and track the ball | M | R2 | ≥ 90 % of visible-ball frames |
| FR-PER-09 | Read score, game clock and period from the broadcast graphic | S | R2 | ≥ 98 % of readable frames *(proposed)* |

### 3.3 Game understanding (GU)

| ID | Requirement | Pri | Rel | Acceptance |
|---|---|---|---|---|
| FR-GU-01 | Detect shots with shooter, location and outcome (make/miss) | M | R2 | vision §4 L2 Shots |
| FR-GU-02 | Segment possessions and their phase (half-court offence, defence, transition) | M | R3 | boundaries ± 2 s ≥ 90 % |
| FR-GU-03 | Detect substitutions and know the five players on the floor for each team | M | R3 | correct five ≥ 95 % of seconds |
| FR-GU-04 | Detect turnovers, rebounds and passes | M | R3 | ≥ 85 % recall / ≥ 90 % precision |
| FR-GU-05 | Recognise screens / pick-and-roll, drives and isolations | M | R4 | ≥ 80 % / ≥ 85 % |
| FR-GU-06 | Infer defensive matchups (who guards whom) and help positions | M | R4 | ≥ 85 % per player-second |
| FR-GU-07 | Record player stints (continuous time on court) | M | R3 | follows FR-GU-03 |
| FR-GU-08 | Segment practice sessions into drills | C | R9 | to be defined |

### 3.4 Analytics (AN)

| ID | Requirement | Pri | Rel | Acceptance |
|---|---|---|---|---|
| FR-AN-01 | Compute movement metrics per player: distance, speed, acceleration, time per court zone, offensive/defensive positioning | M | R1 | within 5 % of hand-measured clips |
| FR-AN-02 | Compute team spacing and shape measures over time | M | R1 | definition documented + checked on clips |
| FR-AN-03 | Produce shot charts with hot and cold zones per player and team, with sample sizes | M | R2 | stats agree with the box score within 3 % |
| FR-AN-04 | Compute points per possession by action, zone, lineup and phase | M | R3 | consistent with possession data |
| FR-AN-05 | Compute lineup and pair ratings (offence, defence, net), with sample sizes | M | R3 | — |
| FR-AN-06 | Compute performance curves against time in the current stint | M | R6 | — |
| FR-AN-07 | Maintain player profiles over time and detect improvement or regression | M | R7 | — |
| FR-AN-08 | Build opponent profiles from their footage | M | R7 | — |
| FR-AN-09 | Compute defensive breakdown measures: late help, lost assignments, penetration by zone | M | R4 | — |

### 3.5 Intelligence (INT)

| ID | Requirement | Pri | Rel | Acceptance |
|---|---|---|---|---|
| FR-INT-01 | Generate insights that state what happened, why, the pattern, what may happen next and what to consider | M | R5 | expert rating ≥ 80 % correct |
| FR-INT-02 | Attach evidence to every insight: sample size, effect size, confidence, linked clips | M | R5 | 100 % (NFR-EXP-01) |
| FR-INT-03 | Withhold insights that fail statistical checks; say "not enough data" | M | R5 | 0 insights shown without passing checks |
| FR-INT-04 | Recommend defensive and offensive adjustments based on observed patterns and the players available | M | R5 | expert "would act on it" ≥ 50 % |
| FR-INT-05 | Detect performance decline within stints and separate fatigue from other causes | M | R6 | beats a minutes-only baseline on later games |
| FR-INT-06 | Recommend rotation timing and the most suitable replacement for the situation | M | R6 | expert rating |
| FR-INT-07 | Produce opponent scouting reports with counter-strategies | M | R7 | expert rating |
| FR-INT-08 | Produce individual development recommendations | S | R7 | expert rating |
| FR-INT-09 | Run what-if scenarios (lineups, schemes) with stated uncertainty | C | R10 | calibration holds |
| FR-INT-10 | Generate live alerts during a game (repeated breakdowns, exploited weakness, unusual performance change) | M | R8 | latency NFR-PERF-03; expert rating |
| FR-INT-11 | Record coach feedback on each insight and use it to rank future insights | S | R5 | feedback stored |

### 3.6 Assistant (AST)

| ID | Requirement | Pri | Rel | Acceptance |
|---|---|---|---|---|
| FR-AST-01 | Answer coaches' questions in natural language using only data in the store | M | R5 | ≥ 90 % correct on the question set |
| FR-AST-02 | Cite the data and clips behind each answer | M | R5 | 100 % of answers |
| FR-AST-03 | Say when the data cannot answer a question | M | R5 | 0 unsupported claims |

### 3.7 Delivery (UI)

| ID | Requirement | Pri | Rel | Acceptance |
|---|---|---|---|---|
| FR-UI-01 | A per-game report (HTML) available after processing | M | R1 | opens on laptop and phone |
| FR-UI-02 | A dashboard with Team overview, Defence, Offence, Player profiles, Shots, Rotation, Scouting, Assistant | M | R5–R7 | each section present when its release is done |
| FR-UI-03 | Visuals: shot charts, heatmaps, movement plots, trend charts | M | R1–R3 | — |
| FR-UI-04 | Jump from any number or insight to the video clips behind it | M | R4 | — |
| FR-UI-05 | Push live alerts to the bench device | M | R8 | — |
| FR-UI-06 | Export reports (PDF) | C | R5 | — |

### 3.8 Data management (DATA)

| ID | Requirement | Pri | Rel | Acceptance |
|---|---|---|---|---|
| FR-DATA-01 | Store each game's results in versioned tables with provenance | M | R1 | stage contract (architecture §6) |
| FR-DATA-02 | Query across games, teams and seasons | M | R3 | — |
| FR-DATA-03 | Import rosters automatically | M | R2 | — |
| FR-DATA-04 | Import official box scores / play-by-play when available | S | R2 | — |
| FR-DATA-05 | Delete a player's or team's data on request | M | R5 | deletion verified |

### 3.9 Evaluation and labelling (EVAL)

| ID | Requirement | Pri | Rel | Acceptance |
|---|---|---|---|---|
| FR-EVAL-01 | Keep a benchmark manifest with in-sample, held-out and new-venue splits | M | R0 | manifest exists |
| FR-EVAL-02 | Produce a scoreboard of all metrics with one command | M | R0 | `results/scoreboard.md` generated |
| FR-EVAL-03 | Provide labelling tools for shot types, boxes, jersey numbers, events, actions | M | R0–R4 | — |
| FR-EVAL-04 | Provide a blind insight-rating page for experts | M | R5 | — |

## 4. Non-functional requirements

| ID | Category | Requirement | Target *(proposed unless noted)* |
|---|---|---|---|
| NFR-ACC-01 | Accuracy | Each perception, event and analytics output meets its target in `vision.md` §4 | per table |
| NFR-GEN-01 | Generalisation | Targets are met on held-out games and at least one venue never seen during development | required for level 3 |
| NFR-GEN-02 | Generalisation | No parameter may depend on venue, team or game | 0 such keys (code review) |
| NFR-TRU-01 | Trust | Unknown over wrong: wrong identities shown ≤ 2 %; wrong homographies ≤ 0.5 % | — |
| NFR-EXP-01 | Explainability | Every insight and assistant answer carries traceable evidence | 100 % |
| NFR-EXP-02 | Explainability | Every number in generated text matches a query result | 100 % (verifier) |
| NFR-PERF-01 | Performance (batch) | A full game processed after the final whistle | ≤ 3 h on one GPU (R1–R7) |
| NFR-PERF-02 | Throughput | Processing keeps up with real time over a full game | ≥ 1× at 5 fps (R8) |
| NFR-PERF-03 | Latency | Play → alert | ≤ 2 min (R8) |
| NFR-PERF-04 | Responsiveness | Dashboard page load / assistant answer | ≤ 3 s / ≤ 15 s |
| NFR-REL-01 | Reliability | No silent data loss: failed reads raise errors; partial outputs are marked | 0 silent failures |
| NFR-REL-02 | Reliability | A failed stage can be re-run without redoing the stages before it | stage contract |
| NFR-AVL-01 | Availability | Live mode during a game | ≥ 99 % of game time (R8) |
| NFR-SCL-01 | Scalability | Store and query a season for several teams | ≥ 300 games without redesign |
| NFR-USE-01 | Usability | A coach finds any dashboard section's main answer quickly | ≤ 3 clicks; plain basketball language, no statistical jargon in headlines |
| NFR-USE-02 | Usability | Language of the interface | English first; French / Kinyarwanda to decide (open) |
| NFR-SEC-01 | Security | Authentication; each team sees only its own data and its opponent scouting | role-based access from R5 |
| NFR-SEC-02 | Security | No secrets in code or git | API keys from environment / secret store |
| NFR-PRV-01 | Privacy | Comply with Rwanda Law No 058/2021; consent via the partner team; data minimisation; documented retention | before the pilot |
| NFR-PRV-02 | Privacy | Fatigue and performance-decline data treated as sensitive: restricted to coaching staff | from R6 |
| NFR-LEG-01 | Legal | Written permission for footage used in the product | before the pilot |
| NFR-MNT-01 | Maintainability | Unit tests for core logic without video; tests pass before merge | all tests green |
| NFR-MNT-02 | Maintainability | Each stage has a doc: method, results, open issues | per stage |
| NFR-REP-01 | Reproducibility | Every reported result traceable to commit, parameters and data manifest | 100 % of scoreboard rows |
| NFR-POR-01 | Portability | Court and evaluation stages run on CPU; GPU optional except for neural models | — |
| NFR-COST-01 | Cost | Running cost through phase 2 | ≈ $0 / month except small API use |

## 5. Traceability: vision capabilities → requirements → releases

| Vision capability | Requirements | Releases |
|---|---|---|
| E Tracking and movement analytics | FR-PER-01…06, FR-AN-01, FR-AN-02 | R1–R2 |
| C Individual player intelligence | FR-PER-07, FR-GU-01, FR-AN-03, FR-AN-07 | R2, R7 |
| J Lineup chemistry | FR-GU-03, FR-AN-05 | R3 |
| B Offensive intelligence | FR-GU-02, FR-GU-04, FR-GU-05, FR-AN-04, FR-INT-04 | R3–R5 |
| A Defensive intelligence | FR-GU-05, FR-GU-06, FR-AN-09, FR-INT-04 | R4–R5 |
| D Fatigue and rotation | FR-GU-07, FR-AN-06, FR-INT-05, FR-INT-06 | R6 |
| F Opponent scouting | FR-AN-08, FR-INT-07 | R7 |
| Coaching intelligence layer | FR-INT-01…03, FR-INT-11, NFR-EXP-01/02 | R5 |
| Head-coach dashboard | FR-UI-01…06 | R1–R7 |
| AI coaching assistant | FR-AST-01…03 | R5 |
| Real-time intelligence | FR-ING-03, FR-INT-10, FR-UI-05, NFR-PERF-02/03 | R8 |
| Practice intelligence | FR-ING-04, FR-GU-08 | R9 |
| Development recommendations | FR-INT-08 | R7 |
| What-if simulation | FR-INT-09 | R10 |

## 6. Acceptance

A requirement is accepted when its acceptance check passes:
- **on held-out games**, measured against labels;
- with the result recorded in the scoreboard, with commit and data version.

Requirements that need people (expert ratings, coach usefulness) are accepted from the rating page records.

## 7. Open issues

| ID | Issue | Owner |
|---|---|---|
| OI-01 | Product camera: broadcast only, or own fixed camera (ADR-0004) | owner |
| OI-02 | Is a fetched league roster allowed as input (A-02)? | owner |
| OI-03 | Do official box scores / play-by-play exist (A-04)? | owner |
| OI-04 | Interface languages (NFR-USE-02) | owner |
| OI-05 | All *(proposed)* targets need the owner's agreement | owner |

## 8. Change log

| Date | Change |
|---|---|
| 2026-12-06 | v0.1 first draft from the product vision and owner decisions |
