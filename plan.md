# Synoptic — joint scouting and strategy plan

Synoptic is a joint FRC scouting platform. It must work at an event with no usable broadcast or internet connection. When video is available, it should reduce manual data entry and let strategists verify important claims against the footage.

This is a proposed architecture, not an inventory of implemented features. Start with the first incomplete milestone below. Keep both source projects runnable as independent baselines.

## Product goals

1. **Perception:** Locate robots on the field, identify teams when evidence permits, and report gaps.
2. **Understanding:** Turn observations into game actions, performance metrics and reviewable video clips.
3. **Strategy:** Help scouts and drive teams prepare for matches, compare partners and build pick lists.

## Recommended architecture

| Subsystem | Starting point | Integration plan |
|---|---|---|
| Robot perception | Crabbots + Parallax | Feed detections, bumper reads and appearance features into a common observation format. |
| Multi-camera infrastructure | Parallax | Calibrate and synchronize main and corner views. Accept main-only footage and isolate failed cameras. |
| Identity optimization | Crabbots + Parallax | Evaluate both whole-match solvers on identical observations. Combine roster constraints, OCR, appearance and motion evidence. |
| Game understanding | Parallax + Crabbots scoreboard timeline | Detect game pieces, shots, passes and interactions. Reconcile estimates with official alliance totals without inventing individual credit. |
| Season adaptability | Crabbots | Separate field geometry, calibration assets, rules, scoring models and scouting forms from the shared engine. |
| Benchmarking | Joint | Maintain one evaluator, versioned inputs, reproducible runs and a blind event-level test set. |
| Deployment | Crabbots desktop packaging + optional remote workers | Support local installation, offline viewing and processing on a separate GPU machine. |
| Scouting application | New Synoptic implementation | Build a shared event workspace for manual scouting, video review, corrections, team profiles and rankings. |
| Strategy tools | New Synoptic implementation | Build autonomous compatibility, match plans, alliance comparisons and collaborative pick lists. |

### System boundaries

```text
Desktop / browser / offline mobile scouting
                   |
             Synoptic API + sync
                   |
    Event records, revisions and artifacts
       |                 |               |
 Manual reports    Vision workers    Analytics and strategy
 and corrections   and review queue  reports and video links
```

- **Clients:** React and TypeScript, with an offline-first mobile web app. Store unsynced reports on-device and support file transfer when networking is unavailable.
- **API and storage:** Python/FastAPI with SQLite for local use and PostgreSQL for shared deployments. Store dense trajectories in Parquet and reference videos, model files and other large artifacts by stable IDs.
- **Vision workers:** Python/PyTorch/OpenCV jobs behind a queue. Run locally or remotely. The app must remain usable without a GPU, model weights or a running worker.
- **Analytics:** Derive metrics from versioned observations and corrections. Keep game-specific rules in season modules. Strategy views consume these metrics rather than reading detector output directly.

## Shared data contract

Define and version the contract before combining inference code. Both adapters must support the same match without overwriting each other's runs.

- **Match:** season, event, match key, roster, alliances, video fingerprint, source frame rate, match start and phase boundaries. Allow a local ID when official metadata is unavailable.
- **Time and position:** retain source frame numbers and match-relative seconds. Use field meters with a documented origin, axes and alliance orientation per season. Mirror coordinates for comparisons only, never in raw records.
- **Evidence:** store camera, calibration interval, timestamp, location, detector confidence, identity evidence and processing run. Preserve unknown teams and distinguish measured positions from interpolated ones.
- **Actions and metrics:** record source observations, time range, attribution method, uncertainty and metric version. Keep official scores, estimated contributions and human observations distinct.
- **Corrections:** append revisions with author, scope and reason. Preserve raw outputs. Recompute affected statistics and flag corrections that cannot be safely applied to a new run.
- **Reproducibility:** record model versions, configuration, code revision and input fingerprints. Cache detections, crops and embeddings so solver experiments can reuse evidence.

## Vision integration

1. Align video, match clock, roster and score timeline. Detect camera changes and validate each calibration against field landmarks.
2. Project detections into field coordinates. Merge simultaneous views without double-counting robots. Retain source observations for review.
3. Collect roster-constrained bumper reads, confirmed appearance examples and motion evidence. Compare TrOCR and PARSeq/S1 on shared crops, then measure their impact on full-match identity.
4. Evaluate the Crabbots track-segment and identity optimizers and the Parallax team-path solver separately. Enforce unique simultaneous team assignments and permit unknown identities. Test expensive visual comparisons selectively at ambiguous crossings.
5. Track game pieces and infer actions using season rules. Do not treat interpolated positions or scoreboard changes alone as proof that a specific robot scored.
6. Route consequential ambiguity to a human reviewer with a short clip, candidate identities and supporting evidence. Propagate confirmed corrections to downstream reports.

## Implementation roadmap — 10 phases

Start with Phase 1 together. After that, the app team can work on Phases 2–3 while the vision team works on Phases 4–6. Rejoin in Phase 7 using the same match and data contract. Mark a phase complete only after demonstrating its exit criteria.

| Milestone | Phases | Deliverable |
|---|---|---|
| M1 — Foundation | 1 | Shared data contract and evaluator |
| M2 — Synoptic Scout | 2–3 | Standalone offline scouting app |
| M3 — Synoptic Vision | 4–6 | Benchmarked multi-camera tracking engine |
| M4 — Synoptic Intelligence | 7–8 | Automated match analysis with human review |
| M5 — Synoptic 1.0 | 9–10 | Competition-ready scouting and strategy platform |

### 1. Agree on one match and one data contract

- Confirm code, model and dataset permissions before copying or distributing assets. Inventory required weights and external services.
- Select one shared match, define the schema and coordinate conventions, and build import adapters for existing outputs before attempting inference integration.
- **Done when:** both runs can be imported side by side, aligned to the same clock and field, and scored by one evaluator. Include checks for missing cameras, unknown identities and mismatched source video.

### 2. Build the event workspace

- Set up local storage, the API and a browser workspace for schedules, rosters, assignments and team profiles. Support both local files and TBA imports.
- **Done when:** an organizer can load an event, assign scouts, restart offline and find the same schedule and assignments without a GPU or API key.

### 3. Deliver offline match and pit scouting

- Support seasonal questions, assignment completion tracking and CSV import/export.
- Build mobile forms, on-device storage, synchronization, conflict review and basic team rankings. Keep manual reports usable without a video.
- **Done when:** two scouts can submit reports offline, reconnect, retry a sync without duplicates and resolve conflicting edits in the team profile.

### 4. Reproduce both vision pipelines

- Publish a benchmark dashboard covering calibration, detectors, bumper readers, appearance models and tracking solvers.
- Pin model revisions and settings, then process the same source videos with each unchanged pipeline. Use Phase 1's evaluator and reserve separate events for blind testing.
- **Done when:** another contributor can reproduce the comparison from the recorded inputs and see accuracy, missed time, runtime and peak memory for each run.

### 5. Combine camera observations

- Calibrate and synchronize views, detect camera movement and merge robot detections in field coordinates. Compare main-only and multi-camera results before changing identity logic.
- **Done when:** a replay demonstrates a robot recovered from a corner view, no double counting where views overlap, and safe fallback when a camera moves or disappears.

### 6. Resolve robot identities across a match

- Test Crabbots TrOCR and appearance v2 alongside Parallax PARSeq/S1 and S4. Evaluate selective Gemma comparisons where digits and appearance disagree.
- Compare bumper readers, appearance models and whole-match solvers using the same cached observations. Test selective visual comparisons after crossings and preserve unknown identities.
- **Done when:** the joint team selects a configuration using the release checks below and documents its trade-offs against both baselines, including sustained swaps and review time.

### 7. Connect video processing and human review

- Support single-video uploads and event batches, queue progress, local and remote GPU workers, and synchronized 2D and 3D replays.
- Connect the selected pipeline to resumable worker jobs with cached evidence. Link each run to the event workspace without replacing scout reports.
- Add a synchronized video and field viewer, identity review and links from statistics to evidence.
- **Done when:** a reviewer can process a video, correct an identity and rerun the job without losing corrections or manual reports. Unusable footage leaves scouting available.

### 8. Add season-specific match analysis

- Track game pieces, passes and shots. Use the evidence to estimate possession, scoring efficiency, robot roles and performance trends.
- Deliver autonomous routine grouping, cycle times, scoring estimates, defense interactions, endgame outcomes, reliability notes and searchable clips.
- **Done when:** each metric exposes its definition, coverage and supporting evidence. Validate action counts and attribution against independently reviewed matches before using them in rankings.

### 9. Deliver strategy and alliance selection

- Support custom ranking weights, first- and second-pick comparisons, shared notes and defensive assignments. Evaluate match simulations, score ranges and win probabilities separately from observed metrics.
- Add timed autonomous overlays, potential collision warnings, opponent summaries, alliance role comparisons, shared pick lists and a draft board.
- **Done when:** a strategist can prepare a six-team match briefing and compare alliance partners offline, with uncertainty and source clips visible. Defer predictions until evaluated against held-out event outcomes.

### 10. Rehearse a full event and prepare the release

- Package the Windows installer, hardware detection, processing presets and model downloads. Document installation, data recovery and season migration.
- Test desktop installation, mobile sync, interrupted jobs, worker outages, backup/restore, season setup and full-event throughput.
- **Done when:** the team can complete a mock event, recover from an outage and export verified scouting data without losing reports or corrections.

## Model selection and release checks

Proposed targets for unseen events, not measured results: at least 95% correct identity within 1 m, at least 85% within 0.5 m, under 0.5% wrong-team time, at least 98% automatic calibration success and under eight minutes per match in standard mode. Specify the reference hardware and enabled features before timing runs.

Use the existing four shared matches as development fixtures, not a blind test. Reserve unseen events for release evaluation. Run both unchanged pipelines first, then compare main-only and multi-camera configurations on identical footage and hardware.

Report correct identity within 1 m and 0.5 m, wrong-team time, longest sustained swap, unnamed time, missed and unprocessed samples, calibration failures and autonomous position error. Separate measured-only results from results including estimates. Record runtime, peak GPU memory, external service cost and human review time.

Set acceptance thresholds before opening the blind set. Review per-match failures as well as averages. Promote changes only when the accuracy, review burden and processing cost trade-offs are documented. Do not add both full inference pipelines to the production path by default.

## Source references

- Crabbots models: [CrabbotsAI/CrabbotsScout](https://huggingface.co/CrabbotsAI/CrabbotsScout). Parallax models: [Git LFS and external checkpoints](https://github.com/Paradox2102/frc-vision-scorer/blob/HEAD/docs/installation.md).
- Crabbots: `../crabbotsStrategyModel/` — `results.md`, `frctrack/eval/paths.py`, `frctrack/tracking/offline.py`, `frctrack/identity/tracklets.py`, `docs/new-game.md` and `app/README.md`.
- Parallax: [repository](https://github.com/Paradox2102/frc-vision-scorer), [scouting export](https://github.com/Paradox2102/frc-vision-scorer/blob/HEAD/docs/scouting-export/README.md), [whole-match solver study](https://github.com/Paradox2102/frc-vision-scorer/blob/HEAD/docs/whole-match-2026-12-20.md) and [ground-truth evaluator](https://github.com/Paradox2102/frc-vision-scorer/blob/HEAD/web/field/gt_scoring.py).
