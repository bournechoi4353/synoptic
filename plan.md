# Synoptic — joint scouting and strategy plan

Synoptic is a fully autonomous FRC scouting platform. Select an event and configure authorized sources once. From then on, the system discovers footage, tracks robots, computes metrics and publishes strategy reports without anyone recording, labeling, correcting or approving match observations. There is no human scouting mode.

**Missing evidence stays missing.** When a feed fails, keep cached results available, retry automatically and mark affected measurements unavailable. Never substitute zero for unknown, manufacture individual credit, or require an operator to unblock the queue. People consume the analysis and make strategy decisions; they are not a data source.

This is a proposed architecture, not an inventory of implemented features. Start with the first incomplete milestone below. Keep both source projects runnable as independent baselines.

## Product goals

1. **Perception:** Locate robots on the field, identify teams when evidence permits, and report gaps.
2. **Understanding:** Turn observations into game actions, performance metrics and reviewable video clips.
3. **Strategy:** Give drive teams automatic match briefings, partner comparisons and ranked pick lists with evidence and uncertainty.

## Recommended architecture

| Subsystem | Starting point | Integration plan |
|---|---|---|
| Robot perception | Crabbots + Parallax | Feed detections, bumper reads and appearance features into a common observation format. |
| Multi-camera infrastructure | Parallax | Calibrate and synchronize main and corner views. Accept main-only footage and isolate failed cameras. |
| Identity optimization | Crabbots + Parallax | Evaluate both whole-match solvers on identical observations. Combine roster constraints, OCR, appearance and motion evidence. |
| Game understanding | Parallax + Crabbots scoreboard timeline | Detect game pieces, shots, passes and interactions. Reconcile estimates with official alliance totals without inventing individual credit. |
| Season adaptability | Crabbots | Separate field geometry, calibration assets, rules, scoring models and action detectors from the shared engine. |
| Benchmarking | Joint | Maintain one evaluator, versioned inputs, reproducible runs and a blind event-level test set. |
| Deployment | Crabbots desktop packaging + optional remote workers | Support local installation, offline viewing and processing on a separate GPU machine. |
| Event workspace | New Synoptic implementation | Publish schedules, ingestion status, coverage, team profiles and rankings from machine data only. |
| Strategy tools | New Synoptic implementation | Build autonomous compatibility, match plans, alliance comparisons and collaborative pick lists. |

### System boundaries

```text
Official event data + authorized video sources
              ↓
Schedule cache → automatic ingest → persistent job queue
                                         ↓
                            Vision workers → quality checks
                                         ↓
Versioned evidence → analytics → offline dashboard and reports
```

- **Clients:** Read-only browser views of local event snapshots. Display freshness, missing footage and analysis coverage separately from performance.
- **API and storage:** Python/FastAPI with SQLite for local use and PostgreSQL for shared deployments. Store dense trajectories in Parquet and reference videos, model files and other large artifacts by stable IDs.
- **Vision workers:** Python/PyTorch/OpenCV jobs behind a queue. Run locally or remotely. The app must remain usable without a GPU, model weights or a running worker.
- **Analytics:** Derive metrics from versioned machine observations. Keep game-specific rules in season modules. Strategy views consume these metrics rather than reading detector output directly.

## Shared data contract

Define and version the contract before combining inference code. Both adapters must support the same match without overwriting each other's runs.

- **Match:** season, event, match key, roster, alliances, video fingerprint, source frame rate, match start and phase boundaries. Allow a local ID when official metadata is unavailable.
- **Time and position:** retain source frame numbers and match-relative seconds. Use field meters with a documented origin, axes and alliance orientation per season. Mirror coordinates for comparisons only, never in raw records.
- **Evidence:** store camera, calibration interval, timestamp, location, detector confidence, identity evidence and processing run. Preserve unknown teams and distinguish measured positions from interpolated ones.
- **Actions and metrics:** record source observations, time range, attribution method, uncertainty and metric version. Keep official scores and estimated contributions distinct.
- **Reprocessing:** preserve raw runs, track source and model revisions, invalidate affected metrics and publish replacements only after automatic quality checks.
- **Reproducibility:** record model versions, configuration, code revision and input fingerprints. Cache detections, crops and embeddings so solver experiments can reuse evidence.

## Vision integration

1. Align video, match clock, roster and score timeline. Detect camera changes and validate each calibration against field landmarks.
2. Project detections into field coordinates. Merge simultaneous views without double-counting robots. Retain source observations for review.
3. Collect roster-constrained bumper reads, confirmed appearance examples and motion evidence. Compare TrOCR and PARSeq/S1 on shared crops, then measure their impact on full-match identity.
4. Evaluate the Crabbots track-segment and identity optimizers and the Parallax team-path solver separately. Enforce unique simultaneous team assignments and permit unknown identities. Test expensive visual comparisons selectively at ambiguous crossings.
5. Track game pieces and infer actions using season rules. Do not treat interpolated positions or scoreboard changes alone as proof that a specific robot scored.
6. Resolve ambiguous segments automatically using other views and whole-match context. Limit retries, retain unresolved identities as unknown and exclude unsupported claims from rankings. Archive supporting clips for playback, not approval.

## Implementation roadmap — 10 phases

See [phases.md](phases.md) for the ten phases, dependencies and acceptance checks. The [Phase 1 comparison](matches/2026cur_qm8.summary.json) uses existing annotations solely as an offline test fixture. No ground-truth file is an input to the event application.

## Model selection and release checks

Proposed targets for unseen events, not measured results: at least 95% correct identity within 1 m, at least 85% within 0.5 m, under 0.5% wrong-team time, at least 98% automatic calibration success and under eight minutes per match in standard mode. Specify the reference hardware and enabled features before timing runs.

Use the existing four shared matches as development fixtures, not a blind test. Reserve unseen events for release evaluation. Run both unchanged pipelines first, then compare main-only and multi-camera configurations on identical footage and hardware.

Report correct identity within 1 m and 0.5 m, wrong-team time, longest sustained swap, unnamed time, missed and unprocessed samples, calibration failures and autonomous position error. Separate measured-only results from results including estimates. Record runtime, peak GPU memory, external service cost, automatic recovery rate and time from footage availability to publication.

Set acceptance thresholds before opening the blind set. Review per-match failures as well as averages. Promote changes only when accuracy, unattended completion and processing cost trade-offs are documented. Do not add both full inference pipelines to the production path by default.

## Source references

- Crabbots models: [CrabbotsAI/CrabbotsScout](https://huggingface.co/CrabbotsAI/CrabbotsScout). Parallax models: [Git LFS and external checkpoints](https://github.com/Paradox2102/frc-vision-scorer/blob/HEAD/docs/installation.md).
- Crabbots: `../crabbotsStrategyModel/` — `results.md`, `frctrack/eval/paths.py`, `frctrack/tracking/offline.py`, `frctrack/identity/tracklets.py`, `docs/new-game.md` and `app/README.md`.
- Parallax: [repository](https://github.com/Paradox2102/frc-vision-scorer), [scouting export](https://github.com/Paradox2102/frc-vision-scorer/blob/HEAD/docs/scouting-export/README.md), [whole-match solver study](https://github.com/Paradox2102/frc-vision-scorer/blob/HEAD/docs/whole-match-2026-12-20.md) and [ground-truth evaluator](https://github.com/Paradox2102/frc-vision-scorer/blob/HEAD/web/field/gt_scoring.py).
