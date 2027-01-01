# Synoptic

Synoptic is an autonomous FRC scouting project. **V21 remains the default event
worker and comparison baseline.** See the [V21 handoff](HANDOFF.md) for setup
and the [earlier benchmarks](benchmark.md) for its evaluation.

## What to use from Crabbots and Parallax

The [December 29 experiments and contributor tasks](benchmarks/2026-12-29/)
recommend the following **opt-in** configuration for the next real matches.

| Stage | Use in Synoptic | Reason |
|---|---|---|
| Main view and match clock | Crabbots detection, calibration, bumper crops and tracking | Keep one source-frame grid and fit autonomous and teleop separately. |
| Path planning | Crabbots v2 | Recovered 1,807 more correct positions than planning with S4 on 35 Scout simulations. |
| Bumper numbers | Parallax S1 first, Crabbots v6 for uncertain crops | Kept 142 more correct reads and two more incorrect ones on 6,104 real crops. |
| Final identity | Parallax S4 appearance in the Crabbots identity solver | On fixed simulated tracks, S4 gained 293 correct IDs and 21 wrong IDs. |
| Missing positions | Parallax corner detectors during gaps, with a two-second threshold | Preserve main sightings and revalidate saved geometry on each recording. |
| Crossings and long losses | Experimental only | S4 helped one corner handoff. The workspace still withholds six reassigned names. Long-gap checks recovered no positions in the latest trial. |

Start with [the combined worker](#combined-synoptic-worker-with-parallax-models)
and [gap-only corners](#fill-gaps-from-parallax-corner-cameras). To check the
results without a GPU, run `python3 benchmarks/2026-12-29/summarize.py`.
See the [model roadmap](model-roadmap.md) for release criteria and the
[product roadmap](plan.md) for later phases.

## Autonomous event workspace (Phases 2–3)

Use a dedicated workspace per event and one writer. Point it at an authorized schedule feed
and a directory populated by an automatic recorder. Example with the offline match fixture:

```sh
mkdir -p local/recordings
python3 -m synoptic.workspace local/cur-event --schedule matches/2026cur_qm8.json \
  --recordings local/recordings
python3 -m synoptic.workspace local/cur-event --watch 30
```

Open `local/cur-event/index.html` locally; reload to see updates. `event.json` contains
team schedules, official scores, input errors, references and job states. SQLite keeps the
schedule, source paths and queue. Restart with `--watch 30` to resume polling, `--scan`
to refresh once, or no flags to rebuild both views offline without touching feeds.
Single scans return nonzero on schedule or directory failure; the watcher retries.

Use a local TBA event matches JSON array (ordered by scheduled time), a single match
manifest, or `{"event_key":"2026cur","matches":[...]}` in schedule order. Each local
match needs `match_key` and `alliances` as in the fixture; optional fields include
`scores` (red/blue integers), `time` (Unix seconds) and TBA-style `videos` references.
Publish complete schedule snapshots by atomic replacement. No API calls or downloads
are made. Missing scores and TBA's -1 remain unknown.

Install `ffprobe` on PATH for footage. Have the recorder atomically publish finalized
MP4, MOV, MKV, M4V or WebM files directly in the configured directory with the event-qualified
match key as a delimited token, e.g. `2026cur_qm8-main.mp4`. Different views can queue
separately. Identical bytes share one SHA-256 job; conflicting match keys hold that
input out of the queue. Missing jobs remain recorded as unavailable. This checks stream
metadata, not full decoding or calibration. No inference runs without `--worker`.

### Offline briefings and recovery

`strategy.html` compares the six teams using named observations from earlier
matches in schedule order. Each distance links to the first observed replay
bin for that phase. `strategy.json` includes sample counts, adjacent pairs
and match evidence. Only 2026 motion is summarized; the final 30 seconds are
reported separately from earlier teleop. Five consecutive 10 Hz bins within
1.2 m on two earlier same-color routes trigger a proximity warning, not a
collision prediction. No alert does not establish compatibility. The partner
pool is unranked pending held-out role and scoring validation.

Missing recordings and failed pipeline upgrades retain the last good replay
and metrics, marked cached. Changed rosters or replacement recordings do not
inherit stale measurements. Damaged replay files are rebuilt from observations;
unreadable views are isolated so other matches can still publish.

Center-line crossings require continuous observations across a 1.5 m band.
When both boundaries share a recording, FFmpeg and ffprobe can produce a silent
clip of the first crossing per team and phase, including up to two seconds
before and after the passage. Cached clips work offline in the original
workspace. Offline rebuilds verify clip checksums without opening recordings.
Run `--scan` with the original recording available to regenerate missing,
damaged or unverified clips. Clips are not included in database backups.

```sh
python -m synoptic.backup local/cur-event local/cur-backup
python -m synoptic.backup local/cur-backup local/recovered --restore
python -m synoptic.workspace local/recovered
```

Use a new destination each time. The snapshot includes SQLite and completed
observation files, not models, logs, raw footage or schedules. Restore checks
hashes before publishing the recovered directory. Rebuild offline before
resuming workers. Supply `--schedule` and `--recordings` again if paths moved.
Keep a separate workspace for every event and season.

### Experimental GPU worker

Use a CUDA-enabled Crabbots environment with PyArrow and `ffprobe` on PATH.
Point `CRABBOTS` to checkout `903736e358d844af94cfd503fc7ede677021e43b` and
`DATA` to its data directory with `models/` and populated `.cache/`. The model
hashes are checked, but checkout revisions are not automatically verified.

```sh
python -m synoptic.workspace local/cur-event --worker CRABBOTS DATA --watch 10 --timeout 3600
```

Each scan attempts one recording. The default inference timeout is 1800 seconds.
The example allows an hour because the full Curie QM8 run exceeded 30 minutes
on a shared RTX 5080. Check progress in the worker log before choosing a limit.
Failures get up to three attempts per recording, roster and pipeline version.
See `event.json` for analysis status and `runs/<analysis>/<attempt>/worker.log`
for errors. The HTML replay uses observed, calibrated positions at 10 Hz.
Separate recordings are aligned by estimated match clocks, not by splitting
composite broadcasts. Confidence and association thresholds are provisional.
The worker fits autonomous and teleop starts separately from countdown transitions
and rejects insufficient clock evidence. `--fast` selects an experimental 10 fps
profile without detector augmentation; its cached results are separate.

To verify both sets of checkpoints, run `python -m synoptic.models DATA/models PARALLAX`
with a Parallax checkout at `b61fe30a02f2fde8a9a978e82875128d78450127`.
`--fetch-parallax` downloads missing files and resolves matching Git LFS pointers
after checking each downloaded hash, including the field landmark model.
By default the worker runs Synoptic V21 only. This is not a paired inference benchmark.

### Combined Synoptic worker with Parallax models

Add `--cascade PARALLAX` to use both projects in one analysis. Use the
Parallax checkout above and install `timm` in the GPU worker environment.
The option works on a workspace or a single worker request.

```sh
python -m synoptic.workspace local/cur-event --worker CRABBOTS DATA --cascade PARALLAX --fast
python -m synoptic.crabbots CRABBOTS DATA REQUEST OUTPUT --cascade PARALLAX --fast
```

Crabbots provides calibration, detection, tracking, bumper crops, the
scoreboard reader and the identity solver. Parallax S4 supplies appearance
vectors for path planning and identity assignment. S1 first scores all
three candidates on the tracked alliance. Synoptic accepts the leading
number if its raw sequence probability is at least 0.50 and its share of
the three candidates' probability is at least 0.98. A weak or ambiguous
crop goes to v6. The identity solver receives one result per crop and can
still reject a low-quality fallback. The thresholds are experimental.

Keep the Crabbots configuration at `ocr_model: v6` and `appearance_model: v2`.
The worker substitutes S4 at the existing v2 loading step. It checks the
original Crabbots installation plus the two pinned Parallax checkpoints.
The combined mode has its own cache key and writes
`cascade` and `cascade_metrics` in `result.json`. Metrics include S1 and
v6 crop counts, batches requiring fallback, S4 embeddings and elapsed
model calls. These timings are already part of the total runtime. This
mode needs no separate Parallax tracking pass or exported track fusion.

#### Use v2 for path planning and S4 for final identity

Add `--v2-planning` alongside `--cascade` to use Crabbots' v2 appearance
model and native robot crops for the offline planner. The second pass
uses S4 on the selected tracks for identity assignment. The S1 thresholds
and v6 fallback stay the same. Without this flag, the combined worker
uses S4 in both passes. Each mode has a separate cache entry.

```sh
python -m synoptic.workspace local/cur-event --worker CRABBOTS DATA --cascade PARALLAX --v2-planning --fast
python -m synoptic.crabbots CRABBOTS DATA REQUEST OUTPUT --cascade PARALLAX --v2-planning --fast
```

This option requires Crabbots' offline tracking configuration. Check
`cascade.planning` for `v2` in `result.json`. In `cascade_metrics`,
`v2_embeddings` and `v2_seconds` cover the planning model calls.
`embeddings` and `s4_seconds` cover S4 calls, which in this mode run
only during the second pass. Call times are included in the job duration.

### Check the main camera

Add `--check-camera` to refit the main camera to the AprilTags and compare it with a second tool:

```sh
python -m synoptic.workspace local/cur-event --worker CRABBOTS DATA --cascade PARALLAX --check-camera
```

After the first camera step the worker runs Crabbots' own tag search. It keeps the new
camera only when at least eight tags spread over the picture support it and no single
tag decides it. Parallax then sets up the same view, and both cameras must put the
field floor in the same place. The verdict is one of two:

- **confirmed**: both agree, at most 0.3 m apart in the middle and at most 10 % of the floor over 0.5 m.
- **look at it**: they differ, one is missing, or robots stand outside the field or have an
  impossible width. `camera_check.jpg` shows the field lines of both cameras on one picture.

Every five seconds the check also compares the main picture with the one the camera was set
on, and with the tracker's own correction in `homography.json`. If the camera moved and the
tracker did not follow, the reason names the time from which it no longer fits. Cuts, replays
and the end of the broadcast cannot be compared and are skipped.

A verdict never stops a run. It is in `camera_check.json`, `worker.log`, `event.json` and
the match table. Without `--cascade` the tag search still runs, and the verdict says that
Parallax is missing. The option has its own cache key; without it nothing changes.

Pixel errors are not used, because wrong cameras can have small ones. The check cannot see
a mistake that both tools share exactly, for example tags that hang in the wrong place.
Field size, tags and lines come from the season's files of both tools.

### Estimate positions between sightings

Add `--fill-gaps` to publish where a robot probably was while no camera saw it:

```sh
python -m synoptic.workspace local/cur-event --worker CRABBOTS DATA --fill-gaps
```

This runs last, after any corner fills, and uses no video, model or game data.

| Time between two sightings | What is published |
|---|---|
| up to 2 s | the tracker's own estimate |
| over 2 s, up to 5 s | a smooth curve that uses the robot's speed before and after the gap |
| over 5 s | the same curve for the first and last 2.5 s, and no position in the middle |

With a sighting on one side only, the tracker's estimate is kept for up to 2.5 s. A gap never
spans the pause between autonomous and teleop. A curve that leaves the field or passes 6 m/s
becomes the straight line between the two sightings. If that line needs more than 6 m/s too,
the position is unknown.

The estimates are in `filled.json` of the run and in a separate `filled` list of `paths.json`.
They keep `source` `interpolated`, `held` or `coasting`, and the replay draws them as rings.
`observations.json` and `frames` hold sightings only, so movement reports, actions and launch
evidence do not use estimates. An unknown position has no row. The name of an estimate rests on
the confidence of the nearest sighting. A robot can still be far from the curve:
it is a guess, not a measurement. The option has its own cache key; without it the output stays the same.

### Fill gaps from Parallax corner cameras

Use `--gap-only` to schedule the Parallax RT-DETR corner detector from the
finished Synoptic main tracks. This experimental option uses a dedicated
Parallax checkout with its CUDA dependencies.

```sh
python -m synoptic.workspace local/cur-event --worker CRABBOTS DATA --cascade PARALLAX --fast --v2-planning --gap-only
```

To keep short interpolations and reuse validated corner geometry between
recordings of the same event, add both options below.

```sh
python -m synoptic.workspace local/cur-event --worker CRABBOTS DATA --cascade PARALLAX --fast --v2-planning --gap-only --min-gap-s 2 --event-calibration
```

For experimental long-gap recovery and teammate crossing checks, add
`--recovery`. The worker runs Parallax whole-match tracking once for
additional identity evidence. To reuse a previous run, supply
`--recovery-cache DIRECTORY` with `DIRECTORY/MATCH_KEY/result.json` and
`DIRECTORY/MATCH_KEY/match.json` from the synchronized Parallax benchmark.
The cache option requires those files for each queued recording. A missing
or mismatched export fails the job. The worker checks the video hash,
fingerprint, frame grid, roster and model versions before using its paths.
The processing time for a cached run excludes the original Parallax pass.

```sh
python -m synoptic.workspace local/cur-event --worker CRABBOTS DATA --cascade PARALLAX --fast --v2-planning --gap-only --min-gap-s 2 --event-calibration --recovery --recovery-cache local/previous-exports
```

Beyond five seconds from a direct main sighting, Synoptic checks Parallax
camera observations against field boundaries, occupied positions and the
three slots per alliance. It uses Parallax's bumper detector to crop the
original video again, then S1 and the v6 fallback to read the digits.
Recovery needs matching high-confidence reads on two distinct nearby
frames in a continuous segment. Nearby teammates and conflicting camera
assignments also trigger a reread. A main-camera name swap requires
repeated reciprocal evidence. Unconfirmed corner handoffs revert to the
original estimate or an empty slot. The original main positions stay fixed.
Inspect `rechecks.json` for the readings and `recovery.json` for decisions
and the before/after patch applied after `corner_fills.json`.

Add `--s4-crossings` to the recovery command to compare robot appearance
across a full teammate encounter. This opt-in mode uses NumPy and the
same pinned S4 checkpoint. It retains the long-gap rules above. It adds
one second of context on either side of each crossing, disputed identity
or corner handoff and merges overlapping windows within a phase.

Synoptic embeds full robot boxes from the original frames, then links them
by appearance and motion within each camera. It compares the linked sequence
with separated sightings from the same camera and phase outside the sequence.
Confident bumper reads add up to 0.06 to a team's score. A conflicting strong
read blocks a change. A relabel requires at least three appearances, mean
cosine similarity of at least 0.70 and a 0.09 lead. Main-camera swaps require
reciprocal support. A corner sighting can move to a teammate's estimated
slot while restoring the other team's estimate. Missing or ambiguous
evidence leaves the main track intact.

`crossings.npz` contains replayable embeddings keyed by source frame and
original team. `crossings.json` records the encounter windows, contributing
frames, similarities, number votes and margins. Inspect the resulting
changes in `recovery.json`. These scores measure visual similarity and
do not estimate the probability that an identity is correct.

**Replay evidence.** Reassignments clear the old confidence. Supported
corrections vote using separate sequence or repeated-read evidence, not a
fabricated probability. Ordinary votes still require 0.8 confidence.
See [the pinned combined profile and publication checks](benchmarks/2026-12-29/Bourne/).

Synoptic uses its main clock and original tracking frames. It searches for
missing teams and estimates between direct observations at least
`--min-gap-s` apart (default and minimum 0.5 s). This comparison uses
source frames and the actual video rate. Exactly two seconds qualifies at
the two-second setting. Open-ended gaps still qualify within five seconds
of an observation.
The nearest same-period observation must have identity confidence of at
least 0.8. The main estimate, or an interpolation between anchors when
absent, selects the calibrated field end. Both ends may run within 1 m of
midfield. Each camera runs at most once per selected frame. Layout and
calibration may sample other frames, and video decoding can span gaps.

Candidates must match the alliance, score at least 0.5 and lie within 2.5 m
of a predicted position. Ambiguous teammates, competing boxes, isolated
detections and implausible jumps are rejected. The worker preserves direct
observations and the main team assignments. No eligible gaps or no usable
corners means zero fills. The detector and merge share the worker deadline
with the main pass. There is no second clock export or full Parallax solve.

With `--event-calibration`, the worker saves only solved camera geometry
and provenance in the workspace's `event_calibrations/` directory.
The event, field, Parallax revision, keypoint model and panel origins
must match. Each new recording gets its own layout and masks. A panel's
right or bottom edge can vary by at most four pixels. Synoptic verifies
each candidate against AprilTags in the current recording. At least two
usable frames are required and the worst error must meet Parallax's
corner drift limit. Failed checks trigger a fresh solve. A failed camera
is retried on a different recording. The worker records the decisions,
source match and errors in `calibration_cache.json`. The threshold and
reuse option are part of the analysis cache key. Previously completed
jobs with the same configuration still use their saved results.

`gap_detections.json` stores the actual frame, camera, target teams and
projected boxes per call. The merge verifies source hashes and recomputes
the schedule. To reproduce the two steps on a fresh completed v2 main run
from the same checkout, run the following commands.

```sh
python -m synoptic.gap_detector PARALLAX REQUEST OUTPUT
python -m synoptic.corners REQUEST OUTPUT --gap-only
```

For standalone runs, put `"min_gap_s": 2` in the same request JSON used
by both commands. Pass `--calibration-cache DIRECTORY` to
`synoptic.gap_detector` to share geometry across runs. Use a fresh main
output directory for each separate analysis.

#### Full Parallax comparison

Use `--corner-fill` with a dedicated Parallax checkout and its CUDA dependencies.
For the v2 planner, S1 reader with v6 fallback and S4 identity features, run

```sh
python -m synoptic.workspace local/cur-event --worker CRABBOTS DATA --cascade PARALLAX --fast --v2-planning --corner-fill
```

This experimental mode runs the main tracker first, then the full local
Parallax whole-match tracker on the same recording, countdown and source-frame
grid. Both processes share the worker timeout. Each mode has its own cache.
All views can inform Parallax's team assignment. Only direct measurements
from calibrated corner cameras can supply a position. Blended main/corner
points and Parallax estimates are excluded.

The worker keeps every observed main point. It can replace a named estimate
or add a missing team if space remains on that alliance. It requires another
nearby corner detection and a confident main observation of the same team
within five seconds in the same period. It skips short gaps between main
observations, conflicting positions, weak detections and implausible jumps.
The main observation supplies the identity confidence. If no corner passes
calibration, a successful Parallax main solve produces zero fills.

The original `tracks.parquet` stays intact. The workspace uses the combined
`observations.json` and lists camera sources in the replay evidence.
`corner_fills.json` records the new points, previous estimates, identity
anchor frames and rejection counts. To repeat the combination alone on a
completed v2 run, keep the matching Parallax export in `OUTPUT/parallax` and
run `python -m synoptic.corners REQUEST OUTPUT`. This command rewrites the
observations and corner evidence files. It needs the original recording,
the main run with `--export-clock`, and the corresponding Parallax run
with `--clock OUTPUT/clock_samples.json`.

### Separate Parallax benchmark

For an experimental local Parallax run, use a dedicated clean Parallax checkout
and its CUDA environment (including `timm`, plus `portalocker` on Windows). From Synoptic run
`python -m synoptic.parallax PARALLAX REQUEST OUTPUT` with the matching worker
`request.json` and a new output directory. Calibration versions are isolated in
the output directory; replay data lives in the checkout. It retries failed cameras on
alternate windows and tries a joint lens for rejected corners without lowering
validation thresholds. Inspect `calibration.json` and `result.json`; only use
a successfully exported `match.json` with the offline evaluator below.

To share countdown evidence and use local EasyOCR instead of Tesseract:

```sh
python -m synoptic.crabbots CRABBOTS DATA REQUEST CRAB_OUTPUT --export-clock
python -m synoptic.parallax PARALLAX REQUEST OUTPUT --clock CRAB_OUTPUT/clock_samples.json --easyocr DATA/.cache/easyocr
```

The countdown file carries OCR reads and the actual Crabbots sampling grid,
bound to the source video hash. Parallax starts every processing window on
that grid, including after the auto pause. When Crabbots runs at a higher
rate, Parallax takes an integer multiple of its frame stride. Synoptic checks
the frame numbers in the saved replay before exporting. It leaves the clock
boundaries and predicted timestamps intact. A clock file from an older run
without `tracking_grid` still supplies OCR only. Regenerate it with
`--export-clock` to synchronize sampling.

If the 10 Hz auto countdown fit starts up to 50 ms before the first frame,
Synoptic clips it to zero and records `unclipped_start_s`. Earlier starts
still fail validation. A completed tracking job alone does not establish a
successful whole-match solve or export.

### QM8 development check

Fresh 2026cur_qm8 runs, scored on the same 7,483 offline reference samples
by original video frame. Counts include estimates except in the measured
column. Wrong means a different team was within the 1 m gate, not swap duration.

| Run | Job time | Correct ≤1 m | Correct ≤0.5 m | Measured correct ≤1 m | Wrong ≤1 m |
|---|---:|---:|---:|---:|---:|
| Crabbots 10 fps, TTA off | 13:23 | 6784 | 5291 | 5777 | 72 |
| Parallax main | 17:55 | 5352 | 3263 | 4647 | 430 |
| Parallax main + both corners | 21:06 | 6176 | 4125 | 5127 | 329 |

Parallax reused automatic calibrations and OCR samples prepared separately;
these timings exclude that preparation. Both runs used S4 and the local student
reader with EasyOCR. The optional live Qwen reader could not load. Corner
landmark solves passed independent validation (left median 0.030 m, right
0.042 m). GPU contention varied. These are development measurements, not
unseen-event acceptance results. The original Crabbots profile remains the
default (92.32% within 1 m on this fixture versus 90.66% for `--fast`).

## Run the offline Phase 1 integration check

From the repository root, `python3 -m unittest discover -s tests -v` runs synthetic fixtures, including CLI failure paths. CSV and JSON use the standard library. For Crabbots Parquet support and its test, install `pyarrow` in a virtual environment.

For **2026 Curie qualification 8**, provide the Crabbots `tracks.csv` or `tracks.parquet` and the original input video. Keep `run_meta.json` beside the tracks if available. The recorded run used `data/overnight/runs/current/2026cur_qm8` from the team's Windows workspace. Do not substitute a different match or an annotated replay.

The following fetches the public [Parallax showcase match](https://parallax.team2102.org/data/events/2026cur/matches/2026cur_qm8.json) and the five published annotation files into ignored storage. The showcase can change; compare input hashes with the [recorded summary](matches/2026cur_qm8.summary.json).

```sh
mkdir -p local/cur/truth
curl -fsSL https://parallax.team2102.org/data/events/2026cur/matches/2026cur_qm8.json -o local/cur/showcase.json
base=https://raw.githubusercontent.com/Paradox2102/frc-vision-scorer/b61fe30a02f2fde8a9a978e82875128d78450127
for team in 2637 2724 3128 6497 6773; do
  curl -fsSL "$base/data/eval/ground_truth/2026cur_qm8/$team.json" -o "local/cur/truth/$team.json"
done
python3 -m synoptic matches/2026cur_qm8.json \
  --crabbots /path/to/tracks.csv \
  --crabbots-video /path/to/2026cur_qm8.mp4 \
  --parallax local/cur/showcase.json \
  --truth local/cur/truth/*.json \
  --output local/cur/comparison.json
```

The CLI prints scores and creates a new JSON file containing both normalized runs, input SHA-256 hashes, the match contract, annotated teams and scores. It refuses to overwrite an existing result. Use a new filename per comparison. The checked-in summary replaces the raw `runs` arrays with `point_counts`.

## Hybrid experiments and action reports

Benchmark full comparison files (not summaries). Repeat `--case` with a
different match and its labels to pool samples. `--check` returns 1 when the
full-rate hybrid misses an accuracy or wrong-team gate. Labels are offline only.

```sh
python3 -m synoptic.benchmark --case local/cur/comparison.json local/cur/truth/*.json \
  --output local/cur/hybrid.json --check
```

`hybrid` associates same-alliance positions within 0.8 m on the exact source
frame, abstaining on conflicts. `selective` replaces only estimated primary
positions with uniquely agreeing secondary measurements. These combine model
outputs, not weights, OCR logits or embeddings. The production tracker remains
Crabbots. Compare `*_shared_frames` too: at unequal frame rates the 10 Hz
evaluator can select primary-only frames even when fusion changes other frames.

Curie QM8 development run (`test1` + automatic three-view `auto5`, five labeled
teams, 1,592 shared frames). Percentages use visible reference samples:

| Shared-frame input | Correct ≤1 m | Correct ≤0.5 m | Wrong ≤1 m | Measured-only correct ≤1 m |
|---|---:|---:|---:|---:|
| Crabbots | 91.97% | 72.04% | 0.88% | 79.25% |
| Parallax | 77.79% | 46.20% | 4.17% | 66.22% |
| Hybrid | 73.97% | 57.49% | 0.40% | 69.69% |
| Selective | 92.53% | 71.68% | 0.96% | 81.85% |

Selective replaced 274 estimates but increased wrong-team time. At full
rate both experiments tied Crabbots at 92.32% within 1 m. Neither passed.
This is not a held-out evaluation.

The workspace publishes `actions.json`, `recommendations.json` and
`recommendations.html` alongside movement reports. For a completed Parallax
benchmark on the same recording, pass its output directory (repeat per run):

```sh
python3 -m synoptic.workspace local/event --parallax-run local/auto5
```

The directory needs `result.json` and that job's `floor_fuel.json.gz`.
Synoptic checks job, model, recording, field and event metadata. A launch box
must agree with a uniquely nearby named robot on the same frame. The 85
corroborated QM8 samples are **not** 85 attempts or scores. Candidates can
suggest partners but remain unconfirmed. Center-line round trips are not
scoring cycles; proximity is not defense and endgame motion is not a climb.
Optional machine-observed piece tracks (`pieces.json` beside `paths.json`;
schema in `synoptic/actions.py`) enable possession and flight analysis.
Parallax launch boxes alone do not provide those tracks. Keep external runs
for re-import after restoring a database backup. Rankings and predictions
stay unavailable pending independent validation.

### Occlusion experiments

```sh
python3 -m synoptic.occlusion --case local/cur/comparison.json local/cur/truth/*.json \
  --output local/cur/occlusions.json
```

Repeat `--case` for additional input pairs. Use normalized Parquet-derived
Crabbots runs and Parallax exports with observation provenance. This sweep
replays cached tracks, not the detectors. Each tracker independently selects
one source frame per 100 ms bin before combining them; replacements require
≤51 ms separation. Measured-only numbers filter that same set of frames.
If all primary provenance is unknown and no secondary measurements are
used, the measured score is `null`, not zero.
Estimates corrected using another camera remain estimates. No labels enter
the policies. Windows are offline and may look ahead.

Three rounds tested age limits and replacement, weighted corrections and
temporal smoothing, then crowd rejection and camera selection. **46 policies
including baseline × five run pairs, one development match** (Curie QM8,
7,483 visible samples, five labeled teams). `smooth_12` uses half-weight
corrections within 1.5 m, tapered over ±1.2 s of uninterrupted estimates.
`guard_corner_1` uses corner evidence within 1 m and ±0.6 s, dropping
unsupported estimates within 0.6 m of another robot. Both also admit isolated
secondary observations of missing teams.

| Primary + secondary | Primary ≤1 m | Smooth ≤1 m | Smooth ≤0.5 m | Smooth wrong | Corner guard ≤1 m | Corner guard wrong |
|---|---:|---:|---:|---:|---:|---:|
| Standard + automatic three-view | 92.32% | 93.47% | 71.92% | 0.83% | 93.29% | 0.65% |
| Standard + earlier three-view | 92.32% | 93.85% | 72.98% | 0.72% | 92.57% | 0.65% |
| Fast + automatic three-view | 90.66% | 91.01% | 70.45% | 0.87% | 90.39% | 0.80% |
| Fast + earlier three-view | 90.66% | 92.02% | 71.20% | 0.84% | 90.63% | 0.72% |
| Fast + main only | 90.66% | 90.75% | 70.48% | 1.04% | 90.22% | 0.84% |

Main-only has no corner donors, so the guard there only removes crowded
estimates. Standard with a hard one-second cutoff alone fell from 6,908
correct samples to 6,551, reducing wrong samples from 69 to 38. On the
automatic three-view run the corner guard instead reached 6,981 correct
and 49 wrong, cutting the longest swap from 1.1 to 0.6 s. No production
change: these results do not meet release gates or establish generalization.

### Video architecture benchmarks

**Synoptic V21** uses the event worker's standard mode.
For a fresh run, use `python -m synoptic.crabbots ROOT DATA REQUEST OUT`
on the configured worker. Then run
`python -m synoptic.video_benchmark config.json scores.json --crabbots`
with `crab` pointing to `OUT` (`result.json` and `tracks.csv`). Omit `para`.
This scores the full match at 10 Hz without rerunning inference or using Parallax.

See [benchmark results and limitations](benchmark.md). For hybrid experiments on the configured
2026 Windows vision worker, run `python -m synoptic.video_benchmark config.json scores.json`
from the directory containing `crab903736e`, `parallax` and `extra`, with
weights under `Y:/crabbotsAI/frctrack_data/models` and the Parallax checkout.
Use a new output path. Config keys:

- `match`: the full [manifest](matches/2026cur_qm8.json) object with six roster teams.
- `video`: approved source video path; `crab` and `para`: corresponding
  run directories with `result.json` and homography or camera calibrations.
- `labels`: array of team annotation paths for offline scoring only.

Paths are relative to the working directory. Output includes input hashes,
sample frames and scores at 1 m, 0.5 m and measured-only 1 m.

Append `--v1 clips` to compare V1 refinements on the original windows or
`--v1 full --rate 10` to solve autonomous and teleop separately across the
whole match. Rates 20, 30 and 60 increase inference density while keeping
the same 10 Hz evaluation grid. Each invocation runs fresh inference.

For cached fusion searches, run `python3 -m synoptic.overnight experiment/overnight.json`
with `{"iterations":100,"cases":[["comparison.json","truth/3128.json"]]}`.
List all labels relative to the config. Use a fresh directory per search.
`overnight.state.json` retains every trial; the local report shows baselines,
leader and latest only. Create `STOP` beside the config to pause between
trials; remove it and rerun to resume.

## Contract v1

- **Match:** [manifest](matches/2026cur_qm8.json) with season, event and match IDs, three stations per alliance (`null` for vacant), field dimensions, source video and clock. Local IDs are allowed. Each run keeps its own track IDs; a team number is not a permanent track ID.
- **Video:** zero-based source frames, never rendered replay frames. The annotation tool's fingerprint is byte length followed by the first 16 hex characters of SHA-1 over the first 4 MiB. It identifies a file, not its authenticity. The Crabbots 720p encode differs from the 1080p annotation video; both correspond to `Pialfz0joK8`, 60 FPS, 12,870 frames. Only explicitly approved same-timeline encodes are accepted. Check frame alignment before adding another; edits, offsets and variable-rate conversions require a separate mapping. The showcase provides only source YouTube ID and FPS, not byte identity.
- **Clock:** use the manifest's reference timeline, not the pipelines' individual clock estimates. Autonomous frames `[373,1575)` map to `[0,20)` seconds; teleop `[1815,10215)` maps to `[20,160)`. Drop the intermission and out-of-play frames. Preserve upstream time as `source_t` when available.
- **Geometry:** absolute WPILib meters, origin at the blue drivers' right corner, +x toward red, +y to the blue drivers' left. Do not mirror red paths. `x_m` and `y_m` are positions, not pixels.
- **Evidence:** `source` distinguishes observed, interpolated, held, coasting and unknown provenance. `team: null` means unnamed. Detector, identity and tracker confidences are separate nullable values. An empty camera list is not proof of an observation. For CSV, non-coasting positions are treated as observed; Parquet `pos_source` provides finer detail.
- **Parallax:** accepts showcase match v1 or [scouting match/event v3](https://github.com/Paradox2102/frc-vision-scorer/blob/b61fe30a02f2fde8a9a978e82875128d78450127/docs/scouting-export/README.md) with source timeline metadata. Use a full v3 export for camera masks and unidentified tracks. The upstream documentation example truncates paths and is not a benchmark.

## Reading the comparison

The evaluator selects one visible annotation per team and one prediction frame nearest each 100 ms bin center. Within each radius, it maximizes one-to-one position matches, then minimizes total distance without using team identities. Each labeled sample counts once as correct, wrong team, unnamed or missed. Unmatched predictions are not scored as false positives because labels are incomplete. No missing truth is interpolated.

The Windows PC replay produced 7,483 labeled samples for five teams; no annotation file was available for 9066. The showcase contains named paths only, with no per-point camera provenance, so its observed-only score is `null`. The two exports have different coverage and processing histories. These numbers check integration, **not** relative model quality, GPU speed or the latest pipelines. Phase 4 requires fresh, pinned runs with equivalent inputs and settings.

## Asset inventory and permissions

No inference weights, external inference services, videos or annotation files are required for the synthetic tests. Keep private inputs and generated runs under `local/`. This repository contains the adapters, match metadata and aggregate results, not either team's pipeline.

| Future inference dependency | Source and requirements |
|---|---|
| Crabbots keypoints v3b, vH2/vA0 detectors, person segmentation, TrOCR v6, appearance v2, roles v2 | [CrabbotsScout model card](https://huggingface.co/CrabbotsAI/CrabbotsScout/tree/340fade9975522ab60ca78cf984bc0b077bf72a3), AGPL-3.0. Confirm the separate source repository's reuse terms with its owners. |
| Parallax main/corner detectors, calibration, panel OCR, S4 appearance, fuel and launch detectors, judge adapter | [Git LFS and installation instructions](https://github.com/Paradox2102/frc-vision-scorer/blob/b61fe30a02f2fde8a9a978e82875128d78450127/docs/installation.md), AGPL-3.0 repository. Check each checkpoint's upstream terms. |
| Optional visual comparisons and segmentation | Gemma base weights and gated SAM 3 have separate provider terms and access requirements. Neither is needed here. |

Public access does not establish redistribution rights for match footage, annotations or upstream model assets. Before packaging any of them, document owner approval or the applicable license, attribution and redistribution obligations. Until then, use authorized local inputs and do not bundle them.
