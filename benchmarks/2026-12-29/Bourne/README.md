# December 29, 2026 · Bourne · Phases 1 and 2

## Phase 1 — Combined baseline

**Historical result, not a new GPU run:** 22,859 / 23,654 (96.64%) within
1 m, including estimates, with 62 wrong-team samples across Curie QM8,
San Diego QM14 and Hopper QM45. The [input manifest](../models.json)
records an RTX 5090. The [RTX 5080 rerun](fresh.md) reached 95.96% on
different encodes. The San Diego run resumed from its original tracks
after validating the effective rate (59.94 fps / 6), not exactly 10 Hz.

The opt-in `--combined-20261229` profile selects the recorded detector and
keypoint hashes instead of weakening V21 verification. Use a **separate**
DATA directory with the three [alternate weights](../README.md) and the
unchanged OCR, appearance and person weights. Use Git checkouts at the
manifest revisions. The worker checks tracked Python/YAML modifications,
records the configuration hash, GPU and Torch version, and separates cached
jobs by model set. V21 remains the control.

From the repository root:

```sh
python benchmarks/2026-12-29/Bourne/check.py
python benchmarks/2026-12-29/Bourne/check.py VIDEO/2026cur_qm8.mp4 VIDEO/2026casnd_qm14.mp4 VIDEO/2026hop_qm45.mp4
python -m synoptic.models DATA/models PARALLAX --combined-20261229
python -m synoptic.workspace local/baseline-cur --schedule matches/2026cur_qm8.json --recordings VIDEO --worker CRABBOTS DATA --cascade PARALLAX --combined-20261229
```

The first check compares code pins, all model hashes and cascade settings
to the manifest and pools the [recorded scores](../labeled-matches.csv).
The second also verifies the three local recordings. Use a separate workspace
and matching schedule for each event. The profile selects 10 Hz, no detector
TTA, v2 planning, S4 identity, S1/v6 OCR, two-second corner gaps and event
calibration. Do not enable recovery for the control. Compare like-for-like
trajectories, not the measured-only workspace report, against the historical
sample counts before claiming reproduction.

## Phase 2 — Publishing corrections

For the experimental run add `--recovery --s4-crossings` to the workspace
command. Do not reuse an old `observations.json` without replaying recovery.
The original confidence belongs to the old name. The new observation instead
stores `identity_evidence`, including the source track, original team,
decision and supporting frames. The same evidence and vote status are in
`paths.json`. Sequence votes require three distinct frames, mean similarity
at least 0.70, a lane margin of 0.09 and support against the old name or
three separate same-lane anchors when its gallery is absent. Repeated-read
corrections need two different frames and reciprocal evidence for swaps.
Conflicting or duplicate assignments abstain. These are evidence thresholds,
not calibrated probabilities.

The local synthetic regression replays four corrected corner observations
through normalization and workspace publication; all four retain their
corrected name. It also checks weak, contradictory and duplicate assignments.
This is **not** a replay of the [six lost 9023 votes](../curie-handoff.csv).
The [QM7 audit](identity.md) found no such measurements at 4342–4372
on the new encode. The only changes were three withheld corner points.
Keep recovery experimental; the historical event remains unverified.

```sh
python -m unittest discover -s tests -q
```
