# Synoptic combined worker • December 29, 2026

**Build on Crabbots for the main camera and path planning. Use Parallax for
appearance, the first bumper read and selective corner tracking.** Keep
standard V21 as the control. The [component table](../../README.md#what-to-use-from-crabbots-and-parallax)
summarizes each choice. These are development results from the fast profile.

## Run it

From the repository root, reproduce the comparisons from these CSVs with
Python 3.10+ and no video, GPU, credentials or network access.

```sh
python3 benchmarks/2026-12-29/summarize.py
python3 -m unittest discover -s tests -v
```

For inference, first [set up an event workspace](../../README.md#autonomous-event-workspace-phases-23)
and [install the GPU dependencies and checkpoints](../../README.md#experimental-gpu-worker).
Replace the three uppercase paths with the Crabbots checkout, its data
directory and a dedicated Parallax checkout. Use a separate workspace for
each event. This command attempts one queued recording.

```sh
python3 -m synoptic.workspace local/cur-event --worker CRABBOTS DATA \
  --fast --cascade PARALLAX --v2-planning \
  --gap-only --min-gap-s 2 --event-calibration
```

- **Main-only control** — omit the last line and its continuation backslash.
  Omitting only `--v2-planning` uses S4 in both passes.
- **Crossing experiment** — append `--recovery --s4-crossings`. This also
  runs whole-match Parallax. To reuse compatible exports, append
  `--recovery-cache DIRECTORY` with `DIRECTORY/MATCH_KEY/{result,match}.json`
  for every recording. See the [cache and evidence checks](../../README.md#fill-gaps-from-parallax-corner-cameras).
- **Compare fairly** — keep the same source frames, clock, roster and inputs.
  Preserve direct measurements separately from estimates. Compare
  `observations.json` and the workspace's `paths.json` as separate outputs.

[Model and video hashes](models.json) record the benchmark inputs. The isolated
benchmark used the public Crabbots vH2, vA0 and v3b files from
[CrabbotsScout revision 340fade](https://huggingface.co/CrabbotsAI/CrabbotsScout/tree/340fade9975522ab60ca78cf984bc0b077bf72a3).
Their SHA-256 values differ from the default [worker pins](../../synoptic/models.py).
The commands above use the repository pins. A stock worker will reject those
three alternate files. Keep verification enabled and record the checkpoint
set when reporting results. Video, labels, model weights and caches are not
included. The local Parallax run used EasyOCR without the optional hosted
labels or live Qwen reader.

## Why this split

**Planning and identity solve different problems.** In [35 labeled Scout simulations](simulations.csv),
v2 planning with S4 identity got 95.36% of 332,660 visible robot samples
correct within 1 m. S4 in both passes got 94.82% and Crabbots alone got
95.11%. The gain over Crabbots came with 52 extra wrong IDs. On
[fixed paths with v6 reads](fixed-tracks.csv), changing only the appearance
model to S4 gained 293 correct IDs, 21 wrong IDs and 314 fewer unnamed samples.
On three Manta recordings, Parallax led in correct IDs (83.09% versus
80.37% for the split) but made 1,128 wrong calls versus 21. Keep the two
simulation sets separate because their visibility rules differ.

**Use S1 to accept clear numbers.** Require a raw sequence probability
of at least 0.50 and at least 98% of the probability among the three
teammates. Defer the rest to v6. On [6,104 matched broadcast crops](reader-and-appearance.csv)
the cascade kept 3,427 correct and 12 wrong reads. v6 alone kept 3,285
correct and 10 wrong. These are retained reads at the existing quality
cutoff, matched within one source frame. S1 increased the amount of usable
evidence. A speedup is unproven because 1,645 of 1,662 batches still called v6.

**Use corners when the main view has a gap.** On [17 labeled trajectories](labeled-matches.csv)
from Curie QM8, San Diego QM14 and Hopper QM45, the two-second threshold
reduced corner calls from 3,083 to 2,044 versus half a second. It also
gained 19 correct samples and added three wrong ones. Open-ended gaps still
require a nearby main anchor. Only Curie benefited overall.

| Correct team within 1 m, estimates included | Curie | San Diego | Hopper | Pooled |
|---|---:|---:|---:|---:|
| Synoptic main | 6,836 | 7,929 | 8,004 | 96.26% |
| With two-second corner rule | 6,929 | 7,929 | 8,001 | 96.64% |
| Change in correct samples | +93 | 0 | −3 | +90 of 23,654 |

The evaluator matched locations one-to-one before checking IDs at 10 Hz.
Missing, unnamed and wrong predictions stayed in the denominator. Curie
lacks one team's labels. These recordings informed the threshold choice.
The [V21 benchmark](../../benchmark.md) used other sample counts and has
its own alignment caveats. Treat both as development evidence.

## Three additional broadcasts

Curie QM7, San Diego QM26 and Hopper QM30 have no full trajectory labels.
**Coverage counts named positions, including incorrect ones.** Each of
4,797 sampled frames contributes six possible team positions.

| [Initial comparison](three-pipelines.csv) | Direct named | With estimates | Mean seconds | Peak GiB |
|---|---:|---:|---:|---:|
| Crabbots | 74.05% | 94.22% | 114.6 | 5.38 |
| Synoptic main | 74.24% | 94.80% | 111.2 | 5.41 |
| Synoptic with gap-only corners | 78.14% | 95.19% | 184.2 | 5.41 |
| Parallax whole match | 69.42% | 97.57% | 600.0 | 2.35 |

The corners supplied 1,122 direct positions, replacing 1,011 estimates and
adding 111 sightings. Curie's cached geometry passed validation. San Diego's
panel moved and Hopper failed tag checks. Both needed fresh calibration.
[Stage timings and VRAM](pipeline-stages.csv) include separate nested model
timers. Parallax also ran scoreboard and game-piece analysis. The comparison
excludes the separate clock export, roughly 18 seconds per match.

### Crossing and long-gap experiment

We reran the same videos, then replayed the previous bumper rules on the
fresh detections to isolate the effect of S4. The table counts direct named
measurements before workspace fusion. The [per-match table](crossings.csv)
also gives the workspace totals and the [individual stage measurements](crossing-stages.csv)
show the runtime breakdown.

| Match | Earlier run | Old rules on fresh tracks | S4 on fresh tracks | Additional S4 pass |
|---|---:|---:|---:|---:|
| Curie QM7 | 7,297 | 7,297 | 7,300 | 18.6 s |
| San Diego QM26 | 7,899 | 7,899 | 7,899 | 13.3 s |
| Hopper QM30 | 7,291 | 7,267 | 7,267 | 25.6 s |
| Total | 22,487 | 22,463 | 22,466 | 19.2 s mean |

- **One changed encounter in 80 windows.** At [Curie frames 4318–4372](curie-handoff.csv),
  the worker restored three measurements and changed four existing labels.
  For the six frames from 4342 through 4372, S4 scored 9023 at 0.74 versus
  11318 at 0.35. Clear frames show 9023. Some digits are obscured. Removing
  the extra crossing reads left all decisions unchanged.
- **Workspace limitation.** The six reassigned points have no identity
  confidence. The workspace needs a vote at 0.8 or above, so it publishes
  those six positions without a team in a single-view replay. Frame 4318
  retains 9023. Cosine similarity is not a calibrated probability.
- **Hopper changed upstream.** The main pass lost 36 earlier detections,
  gained 18 others and left four more shared detections unnamed. Both
  decision rules gave the same final coverage on these new inputs.
  Of 180 main-camera crops reviewed with predictions hidden across the
  three matches, 63 were readable, 62 agreed and one lacked a detection.
- **Long losses remain open.** None of 93 candidates beyond five seconds
  from a main sighting met the two-read rule. Curie team 11304 still had
  an 81.9-second gap. The cost of a full second pipeline is hard to justify
  for routine events.

The RTX 5090 crossing runs averaged 317.4 seconds with cached Parallax
exports and peaked at 5.41 GiB per process. Host CPUs and calibration times
varied substantially. The extra S4 pass averaged 19.2 seconds. The earlier
Parallax exports cost another 618.1 seconds per match on average. Timings
exclude provisioning, transfer and interpreter startup. Process samples
roughly every 0.35 seconds can miss short peaks. Empty memory cells mean
insufficient samples. Do not add nested rows to their parent stage.

### Separate stress test

We [injected 27 swaps](injected-swaps.csv) into the real main-camera tracks.
For five consecutive close samples we exchanged two teammates' assigned
names while keeping each crop, embedding and read with its physical box.
A full repair restores every pair to its original assignment. The old rule
repaired 10, S4 alone repaired 15 and S4 with number support repaired 15.
Five were fixed only by the old method. These are artificial errors with
the original assignment as a reference. They do not establish real-world
accuracy.

## Next steps for contributors

1. **Carry identity evidence into the workspace.** Trace [crossings](../../synoptic/crossings.py)
   through [fusion](../../synoptic/fusion.py) and [publication](../../synoptic/worker.py).
   Add a test that follows an accepted correction from the source frame
   through `paths.json`. Define when the evidence warrants a vote and when
   to abstain. Retain the duplicate-team and conflicting-view safeguards.
2. **Test the fallback.** In [recovery](../../synoptic/recovery.py), try
   repeated reciprocal bumper reads when S4 abstains. Test the five
   old-rule-only repairs, score all 27 cases and count changes outside
   the injected intervals. Check real crossings before promoting the rule.
3. **Cut repeated inference.** Preselect encounter frames and clean reference
   crops in [recheck](../../synoptic/recheck.py). A replay omitted 10,087 of
   22,466 embeddings without changing decisions. Verify output parity, wall
   time and peak VRAM. Test batching deferred v6 crops separately.
4. **Validate across events.** Label more crossings and long losses, measure
   wrong-team duration and verify camera drift handling. Follow the
   [held-out event plan](../../model-roadmap.md#4-validate-on-unseen-events)
   before changing defaults. Keep the six development broadcasts out of the
   blind evaluation.
