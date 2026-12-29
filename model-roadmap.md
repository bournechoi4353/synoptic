# Synoptic model roadmap

**Keep V21 as the baseline.** The [December 29 component trials](benchmarks/2026-12-29/)
tested parts of V24–V29 in an opt-in worker. They used a fast profile and local
Parallax inference. Reproducing V22–V23 and validating a release on unseen
events remain open. If a standalone pipeline meets the release targets,
prefer it over a more expensive combination.

## 1. Establish comparable baselines

| Version | Pipeline | Status |
|---|---|---|
| V1–V20 | Exploratory architectures and V1 refinements | [Development benchmarks](benchmark.md); not release candidates |
| V21 | Standard Crabbots tracking and identity pipeline | Current baseline; repeat full-match scoring on verified inputs |
| V22 | Native Parallax whole-match pipeline with upstream defaults | Next: pin the latest revision, weights and configuration |
| V23 | Parallax [published whole-match configuration](https://github.com/Paradox2102/frc-vision-scorer/blob/HEAD/docs/whole-match-2026-12-20.md) | Reproduce the study and isolate differences from V22 |

Run two separate comparisons:

1. **Reproduce the study.** Use its four development matches, evidence inputs,
   camera settings, solver and native 4 Hz evaluator. Compare per-match scores
   and the reported 96.36% average within 1 m. Document unavailable inputs and
   deviations. If using cached evidence, report solver replay separately from
   end-to-end video inference.
2. **Compare V21–V23 on equal terms.** Use identical full videos, approved
   frame alignment, rosters, phase boundaries, hardware and a common 10 Hz
   evaluation grid. Compare main-only runs first, then additional views where
   supported. Keep CASND QM14 and Hopper QM45 provisional until alignment is
   verified. Never rank a native 4 Hz result against a 10 Hz result.

Record source and model revisions, configuration, input hashes, enabled cameras,
runtime, peak GPU memory and service cost. Report measured-only and
estimate-inclusive scores separately. Keep missing and unprocessed samples in
the denominator. Use annotations only for offline scoring.

**Exit criterion:** explain the largest per-match discrepancies or document
what remains unresolved. Select a standalone baseline and a specific failure
to address before starting V24.

## 2. Compare components

Hold the rest of the pipeline fixed. Reuse the same frames, crops or detections
so each experiment tests one change.

| Component | Compare | Measure |
|---|---|---|
| Detection | vH2/vA0 vs. Parallax main and corner detectors | Recall, duplicates and field-position error by camera |
| Bumper OCR | TrOCR vs. PARSeq/S1 | Correct reads, false reads and abstentions by bumper size |
| Appearance | Appearance v2 vs. S4 | Identity recovery after crossings and occlusions |
| Identity | Tracklet optimization vs. whole-match paths | Wrong-team time, longest swap and unnamed time |
| Calibration | Field keypoints vs. multi-camera calibration | Automatic success, landmark error and recovery after camera cuts |
| Game understanding | Scoreboard timeline vs. game-piece and action tracking | Event timing and agreement with official alliance totals; no individual credit from score changes alone |

## 3. Test targeted improvements

These are experiments, not a cumulative feature list. Start each from the
best accepted baseline and skip changes unsupported by the failure analysis.

| Version | Experiment | Evidence needed to retain it |
|---|---|---|
| V24 | Combine OCR reads using confidence and roster constraints | More correct identities without more false reads |
| V25 | Combine appearance features at ambiguous crossings | Fewer sustained swaps than the better single encoder |
| V26 | Fuse synchronized camera detections | Fewer missed robots without double-counting; main-only fallback still works |
| V27 | Reconcile whole-match identity paths | Less wrong-team time without hiding errors through excessive abstention |
| V28 | Recover short occlusions using motion constraints | Lower position error; reconstructed positions remain marked as estimates |
| V29 | Run secondary inference only on ambiguous segments | Recover most of the accuracy benefit at lower runtime and cost than always running both pipelines |
| V30 | Freeze the strongest validated configuration, standalone or hybrid | Repeatable full-match improvement across development events within the processing budget |

Before each run, define the primary metric and allowable regressions in
coverage, wrong-team time and cost. Compare against the baseline per match
and per event, not just on average. Revert changes that fail those checks.

## 4. Validate on unseen events

Target at least **50 matches across 5–10 events**. Reserve entire events for
blind testing. Keep the four shared development matches out of the blind set.
Freeze the candidate, hardware, settings, scoring rules and thresholds before
opening the holdout. Run unattended from footage ingestion through publication.

| Metric | Release target | Stretch goal |
|---|---:|---:|
| Correct identity within 1 m | ≥95% | ≥98% |
| Correct identity within 0.5 m | ≥85% | ≥92% |
| Wrong-team time | <0.5% | <0.1% |
| Automatic calibration success | ≥98% | ≥99.5% |
| Processing time per match in standard mode | <8 min | <4 min |
| Manual interventions | 0 | 0 |

Report failures, retries, worst-event performance and time to publication
alongside aggregate results. Measure wrong-team duration directly, not as a
fraction of labeled samples. If the candidate misses a release target, keep
the current baseline and reserve new unseen events for the next release test.
