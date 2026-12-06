# CourtVision — software development life cycle (SDLC)

Status: draft v0.1, 2026-12-06. How work moves from an idea to a released, measured capability. It is
written for a team of one developer plus Claude. Where the project already has a practice that works, this
document writes it down rather than replacing it.

## 1. Lifecycle model

**Iterative and incremental, release-driven, with two-week sprints and a gate at the end of each release.**

- **Releases (R0–R10, `vision.md` §3)** are the increments. Each delivers something a coach can see and has
  measurable exit criteria.
- **Sprints (2 weeks)** are the planning rhythm inside a release.
- **Gates:** a release is closed only when its exit criteria are met on held-out data, and the owner says so.

Why not pure waterfall: the methods are research. We find out what works by measuring, so detailed design
up front would be wrong half the time. Why not pure agile: the "done" for perception and insight work is a
measured accuracy, not a working feature, so it needs explicit evaluation gates.

## 2. Phases of one release

```
 ┌──────────────┐  ┌─────────┐  ┌────────────────────┐  ┌───────────────┐  ┌──────────┐  ┌──────────┐
 │1 Requirements│─▶│2 Design │─▶│3 Build + experiment│─▶│4 Held-out eval│─▶│5 Release │─▶│6 Feedback│
 │  & labels    │  │  & ADRs │  │  (sprints)         │  │  (once)       │  │  gate    │  │  (pilot) │
 └──────────────┘  └─────────┘  └────────────────────┘  └───────────────┘  └──────────┘  └──────────┘
        ▲                                                                                       │
        └────────────────────────── findings feed the next release ─────────────────────────────┘
```

| Phase | Activities | Outputs | Exit check |
|---|---|---|---|
| 1 Requirements and labels | refine the release's FRs and NFRs; define metrics; plan and create labels | updated `requirements.md`; labels in the benchmark | every FR has a measurable acceptance check; labels exist for it |
| 2 Design | update `architecture.md`; write ADRs for significant choices; define table schemas | ADRs; schema | owner agrees with the design |
| 3 Build and experiment | implement in sprints; experiments on in-sample data only (§4) | code, tests, stage doc with in-sample results | Definition of Done per item (§6) |
| 4 Held-out evaluation | freeze code and parameters; run once on held-out games and the new venue | scoreboard rows (held-out) | results recorded honestly, pass or fail |
| 5 Release gate | compare with the exit criteria; decide release / iterate / re-scope | release note; git tag; merge to `main` | owner decision |
| 6 Feedback | show to the partner team or expert; collect ratings | feedback records; backlog items | — |

If the held-out evaluation fails, the release goes back to phase 3 with a new hypothesis. The used held-out
games then count as "seen". After two failed rounds, new held-out games are added (§4).

## 3. Work items

| Type | What | Example | Sized in |
|---|---|---|---|
| Epic | one capability of a release | E1.2 Team assignment | — |
| Story | a user-visible or measurable result | "Each track gets team A / B / referee, ≥ 98 % on held-out" | S (≤ 1 day), M (2–3 days), L (≤ 1 week) |
| Task | a step of a story | "cluster jersey crops per game" | hours |
| Spike | a time-boxed experiment to answer a question | "Can the existing detector find RBL players? 2 days" | fixed time box |
| Bug | wrong behaviour against a requirement | — | — |
| Label job | creating ground truth (owner time) | "shot types, 5 games × 10 min" | owner hours |
| Decision | a choice for the owner | "camera source" | — |

IDs: `E<release>.<n>` for epics, `S<release>.<n>.<m>` for stories (see `project/work_plan.md`).

### Definition of Ready (before an item enters a sprint)

- The goal and acceptance check are written, and they link to an FR or NFR or a metric.
- The inputs it needs (data, labels, decisions) exist, or are planned in the same sprint.
- It is sized S, M or L. Anything bigger is split.

## 4. Experiment protocol (perception, events, insights)

The project already follows this. It is written down here so it is applied every time.

1. **Hypothesis first:** what change, what metric, what result is expected.
2. **Develop on in-sample games only.** Parameters are chosen there.
3. **Freeze**, then run **once** on held-out games and the new venue. Record the result whether it is
   better or worse.
4. **Never tune on held-out results.** If a held-out result causes a change, those games become in-sample,
   and that is recorded in the benchmark manifest.
5. **Label the evidence level** of every number: *measured* or *by eye*; *in-sample* or *held-out*.
6. **Record negative results** (e.g. "Stage 3 does not fix drift", "smooth_grow 41 not adopted"). They stay
   in the stage doc.
7. **Changes to the benchmark** (new games, new labels) are versioned in the manifest. Scoreboard rows name
   the manifest version.

## 5. Source control and review

| Practice | Rule |
|---|---|
| Branches | `main` holds released work. One branch per epic or story: `r1-player-detection`, `r0-benchmark`. |
| Commits | small; imperative subject saying what changed and why ("Add backward fill to the court tracker …"); results recorded in their own commits ("Record …") |
| Pull requests | one per story, into `main` (or into the release branch); description: what, why, evidence; links to the work item |
| Review | self-review of the diff + `/code-review`; `architecture-reviewer` for design changes; `test-reviewer` when tests change |
| Merge | only when the Definition of Done is met |
| Tags | `r<N>.<patch>` when a release passes its gate (e.g. `r1.0`) |
| Never committed | videos, model weights, secrets, large images (already in `.gitignore`) |

Note: the `rbl-lane-detection` branch is 25 commits ahead of `main`, and `main` has nothing it lacks. Merging
it at the end of the court-calibration work (plan §1.2) brings `main` up to date.

## 6. Definition of Done

A story is done when:

1. The code is on a branch with a PR, and has been reviewed (§5).
2. Unit tests cover the new logic without needing video (as in `tests/`). All tests pass.
3. If behaviour changed: the evaluation was run and its scoreboard rows were updated, with evidence level,
   commit and data version.
4. The stage doc in `docs/` is updated: method, results, open issues. The README layout is updated if files
   were added.
5. No per-venue or per-game parameters (NFR-GEN-02). No secrets. Failures raise errors instead of
   hiding them (NFR-REL-01).
6. The acceptance check in the story is met, **or** the story is closed as "not met", with the result
   recorded and a follow-up item created.

A release is done when all of its stories are done, its exit criteria are met on held-out data, and the
owner signs off at the gate.

## 7. Testing and quality strategy

| Level | What | When |
|---|---|---|
| Unit | geometry, model fitting, gates, parsing; synthetic data (e.g. synthetic court in `test_court_tracker.py`) | every change; CI (proposed) |
| Integration | a stage over a short stored clip; checks schema and determinism | every change to the stage |
| Evaluation | benchmark metrics against labels (scoreboard) | every change to the method; release gate |
| Regression | scoreboard diff: a metric that drops by more than its noise level blocks the merge | every PR that changes a stage |
| Performance | time and memory per frame, per game; fits 7.6 GB (dev) or GPU budget | per release; continuously from R8 |
| Human evaluation | expert and coach ratings of insights (blind) | R5+ |
| Security / privacy | `security-review-gate` for authentication, data access, secrets | R5+ (dashboard) |

Current state: 124 unit tests, all passing (run 2026-12-06, about 2.3 min). No CI and no linter yet.
Proposed: add GitHub Actions for the tests, and ruff, as part of R0.

## 8. Ceremonies and cadence (one-person version)

| When | What | Time | Output |
|---|---|---|---|
| Sprint start (every other Monday) | planning: choose items from the backlog, check capacity (owner hours for labelling and review) | 30 min | sprint list in `project/work_plan.md` |
| Weekly | progress check: blockers, decisions needed | 10 min | — |
| Sprint end | review: scoreboard changes and demos; short retrospective (keep / change) | 30 min | `project/sprints/sprint-NN.md` |
| Monthly | roadmap and risk review; update the scorecard levels | 30 min | updates to `plan.md`, `project/risk_register.md` |
| Release end | release gate (phase 5) | 30 min | release note; tag |

## 9. Change control

- **Requirements and targets** change only by recording the change in `requirements.md` §8 (date, what,
  why). The vision changes only by the owner.
- **Architecture** decisions are made through ADRs (`docs/adr/`). Superseded ADRs are kept and marked.
- **Scope changes** in the middle of a release are written in the sprint review. They then move the
  release's exit criteria explicitly, never silently.

## 10. Roles (RACI)

R = responsible, A = accountable, C = consulted, I = informed.

| Activity | Owner | Claude | Expert / partner |
|---|---|---|---|
| Vision, priorities, targets | A/R | C | C |
| Requirements | A | R | C |
| Architecture, ADRs | A | R | — |
| Code, tests, evaluation scripts | A | R | — |
| Labels | A/R | C (tools, pre-labels) | R (tactical labels) |
| Held-out evaluation and reporting | A | R | — |
| Release gate | A/R | C | I |
| Insight ratings, pilot feedback | A | C | R |
| Footage rights, privacy, partner contacts | A/R | C | C |

## 11. Tooling

| Need | Tool |
|---|---|
| Code, review, tags | git + GitHub (`Orrie-Dan/CourtVision`) |
| Work tracking | GitHub Issues (one per backlog item) + Milestones (one per release) + project board https://github.com/users/Orrie-Dan/projects/1; plan in `project/work_plan.md` |
| CI | GitHub Actions (proposed) |
| Docs | Markdown in `docs/` |
| Labels | own HTML tools; CVAT or Roboflow for boxes |
| Compute | laptop + Kaggle; cloud GPU later |
