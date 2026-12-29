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

## Implementation milestones

### 1. Establish the integration contract

- Confirm code, model and dataset permissions before copying or distributing assets. Inventory required weights and external services.
- Select one shared match, define the schema and coordinate conventions, and build import adapters for existing outputs before attempting inference integration.
- **Done when:** both runs can be imported side by side, aligned to the same clock and field, and scored by one evaluator. Include checks for missing cameras, unknown identities and mismatched source video.

### 2. Deliver an end-to-end scouting workflow

- Build event setup, roster and schedule import, scout assignments, offline match and pit forms, sync, team profiles and basic rankings.
- Add a synchronized video and field viewer, identity review and links from statistics to evidence.
- **Done when:** a scout can submit a report offline, sync it without duplicates, resolve a conflicting edit and view the resulting team profile without video. An imported match can be reviewed and corrected without losing the manual report.

### 3. Integrate and validate vision workers

- Add resumable processing jobs, calibration checks, cached intermediate results and adapters for both pipelines. Test component substitutions one at a time.
- **Done when:** a video can be processed through the app, reviewed and reprocessed without losing corrections. A failed corner view falls back to available views; unusable footage leaves manual scouting intact.

### 4. Add season-specific match analysis

- Deliver autonomous routine grouping, cycle times, scoring estimates, defense interactions, endgame outcomes, reliability notes and searchable clips.
- **Done when:** each metric exposes its definition, coverage and supporting evidence. Validate action counts and attribution against independently reviewed matches before using them in rankings.

### 5. Deliver strategy and alliance selection

- Add timed autonomous overlays, potential collision warnings, opponent summaries, alliance role comparisons, shared pick lists and a draft board.
- **Done when:** a strategist can prepare a six-team match briefing and compare alliance partners offline, with uncertainty and source clips visible. Defer predictions until evaluated against held-out event outcomes.

### 6. Rehearse a full event

- Test desktop installation, mobile sync, interrupted jobs, worker outages, backup/restore, season setup and full-event throughput.
- **Done when:** the team can complete a mock event, recover from an outage and export verified scouting data without losing reports or corrections.

## Model selection and release checks

Use the existing four shared matches as development fixtures, not a blind test. Reserve unseen events for release evaluation. Run both unchanged pipelines first, then compare main-only and multi-camera configurations on identical footage and hardware.

Report correct identity within 1 m and 0.5 m, wrong-team time, longest sustained swap, unnamed time, missed and unprocessed samples, calibration failures and autonomous position error. Separate measured-only results from results including estimates. Record runtime, peak GPU memory, external service cost and human review time.

Set acceptance thresholds before opening the blind set. Review per-match failures as well as averages. Promote changes only when the accuracy, review burden and processing cost trade-offs are documented. Do not add both full inference pipelines to the production path by default.

## Source references

- Crabbots: `../crabbotsStrategyModel/` — `results.md`, `frctrack/eval/paths.py`, `frctrack/tracking/offline.py`, `frctrack/identity/tracklets.py`, `docs/new-game.md` and `app/README.md`.
- Parallax: [repository](https://github.com/Paradox2102/frc-vision-scorer), [scouting export](https://github.com/Paradox2102/frc-vision-scorer/blob/HEAD/docs/scouting-export/README.md), [whole-match solver study](https://github.com/Paradox2102/frc-vision-scorer/blob/HEAD/docs/whole-match-2026-12-20.md) and [ground-truth evaluator](https://github.com/Paradox2102/frc-vision-scorer/blob/HEAD/web/field/gt_scoring.py).
