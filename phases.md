# Synoptic — ten phases for autonomous scouting

**Production rule:** no scout assignments, pit forms, match reports, identity corrections or approval queues. Selecting an event and configuring feeds is setup. Every subsequent match must advance independently, even when another match is missing or uncertain.

| Milestone | Phases | Deliverable |
|---|---|---|
| Foundation | 1 | Common evidence format and evaluator |
| Event automation | 2–3 | Persistent event workspace and unattended video intake |
| Vision | 4–6 | Benchmarked multi-camera paths and identities |
| Intelligence | 7–8 | Unattended processing and season analytics |
| Release | 9–10 | Strategy reports and competition deployment |

Phases 2–3 and 4–6 can proceed independently after Phase 1. Join them at Phase 7. See [plan.md](plan.md) for system boundaries and release targets.

### 1. Shared data contract

Version field coordinates, clocks, evidence provenance and run identifiers. Import both tracking formats. Inventory model licenses before redistribution.

**Done when:** two real exports align to one timeline and evaluator with missing cameras, unnamed robots and input mismatches tested. [Curie QM8 evidence](matches/2026cur_qm8.summary.json) verifies integration, not inference quality. Existing annotations are for offline benchmarking only.

### 2. Event workspace

Load local schedules or The Blue Alliance (TBA) data. Persist match order, alliances, official scores and video references. Generate an offline browser dashboard and machine-readable snapshot with a team directory and per-team schedules.

**Done when:** restarting without a network, API key, labels or GPU restores the schedule and team histories. An invalid refresh cannot erase the last good event.

### 3. Automatic footage discovery and job creation

Watch authorized recording directories and refresh official video references. Match files to scheduled matches, probe streams, fingerprint sources and enqueue each distinct input once. Distinguish unavailable, ambiguous, invalid and queued inputs. Retry on subsequent scans, including after restart.

**Done when:** an unattended recording feed can add a late match, replace a broken file and restart without duplicate jobs. A missing or ambiguous input does not block another match. A link alone is not a downloaded recording, a queued job is not a completed analysis, and no data-entry fallback exists.

### 4. Reproduce both vision baselines

Pin model revisions and settings. Run both unchanged pipelines on the same video and hardware. Benchmark calibration, detection, bumper reads, appearance and tracking. Hold out entire events.

**Done when:** another contributor can reproduce accuracy, missed time, throughput and peak memory. Ground truth is isolated from inference.

### 5. Combine camera observations

Detect layouts, calibrate and synchronize views, detect camera movement and fuse observations in field coordinates. Compare main-only and multi-camera results.

**Done when:** replay shows corner recovery without double counting and automatic fallback when a view moves or disappears.

### 6. Resolve identity without intervention

Compare TrOCR, PARSeq/S1, appearance v2/S4 and both whole-match solvers on cached evidence. Escalate ambiguous crossings to additional machine comparisons within a fixed budget.

**Done when:** the selected configuration meets documented coverage and swap criteria. Unresolved robots remain unnamed without delaying publication of reliable observations.

### 7. Run the full pipeline unattended

Connect the queue to local or remote workers. Add leases, retry limits, calibration and identity gates, versioned results, synchronized replay and automatic invalidation after source changes.

**Done when:** a new recording produces a report without clicks. A crashed worker resumes safely; a permanently bad source produces an explicit gap, not a stalled event.

### 8. Infer season-specific actions and metrics

Infer possession, shots, passes, cycles, defense, autonomous routines and endgame actions from trajectories, game pieces and official timing. Reconcile alliance totals without forcing unsupported individual attributions.

**Done when:** every published metric exposes its method, coverage and evidence. Insufficient evidence yields unknown, not zero. Validate on held-out footage before enabling rankings.

### 9. Generate strategy and alliance-selection reports

Automatically refresh opponent summaries, timed autonomous overlaps, role fit and ranked partner recommendations when results change. Validate any simulations separately.

**Done when:** a six-team briefing and pick list are available offline, with confidence, coverage and supporting clips. Missing data does not silently penalize a team.

### 10. Rehearse and release

Package installation, hardware detection, model provisioning, backups and season migration. Rehearse a full event with outages, corrupted footage, worker interruptions and schedule changes.

**Done when:** the entire event runs from configuration through report generation with zero per-match intervention, no duplicate results and explicit coverage gaps.
