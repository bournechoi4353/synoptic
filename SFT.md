# SFT development experiments

The smaller pilot learns field proposals with a CNN, camera projection and
temporal attention. The larger experiment tests the image encoder separately:
a 515,018-parameter residual pyramid predicts two spatial maps for blue and red
bumper bottoms. It learns from overlapping boxes from two frozen detectors,
not from manual annotations. The teachers are not needed at inference.
This is not yet a replacement for tracking or team identification.

## Reproducing the pyramid runs

Use the GPU checkout and the same `Y:\synoptic` assets (including `extra`,
Parallax weights, Curie camera layout and frame configuration) and adjacent
Crabbots data. Run from a directory containing the `synoptic` package.

```bat
python -m synoptic.sft_archive Y:\synoptic train --limit 65
python -m synoptic.sft_pretrain train run63 --epochs 10 --validation-keys 2026hop_qm80 2026hop_qm118
python -m synoptic.sft_localize Y:\synoptic run63\best.pt curie63.json
```

Use separate cache directories for limits 14, 38 and 65. The trainer reads
all eligible cache files, not just the most recent additions. Hopper QM45 is
excluded. Check the archive log for skips. Seed 42, batch 24, 640×240 RGB,
one frame per second before teacher filtering. The two validation recordings
provide 314 frames. The checkpoint minimizes validation spatial negative
log likelihood. Each run saves source fingerprints, teacher pins, code hashes,
metrics and weights. Use a fresh output directory per run.

| Hopper train matches | Train images | 10 epochs, RTX 5080 | Curie ≤1 m | ≤0.5 m | ≤0.25 m |
|---:|---:|---:|---:|---:|---:|
| 36 | 5,622 | 111.4 s | 4,758 | 1,973 | 494 |
| 63 | 9,790 | 190.7 s | 4,854 | 1,995 | 540 |

Times cover epoch sweeps including validation, not video decoding, teacher
inference, setup or Curie evaluation. The 12-training-match pilot took
40.3 seconds for ten epochs because it reused only 1,854 cached images.

Curie QM8 is an offline development fixture, **not a blind test**. Counts
are one-to-one matches against 7,458 visible samples from five annotated
robots at 10 Hz. There are 9,600 anonymous proposals across 1,600 frames.
The evaluator ignores team and color. Fixed top-six recall does not measure
false-positive rate, calibration quality in isolation or identity accuracy.
The 63-match result is 65.1% at 1 m but only 26.7% at 0.5 m.

## Camera and event controls

Cache the single San Diego development recording with
`python -m synoptic.sft_archive Y:\synoptic train --san-diego`.
Add `--san-diego` to pretraining to include its 157 images (539 targets);
otherwise it stays excluded. This is a small domain addition, not balanced
multi-event training. Keep the fixed Hopper validation keys. Compare with
and without `--keystone` in each case. Keystone adds a projective warp to
rotation, crop, zoom, exposure and reflection, moving target coordinates
with the image. None of these transforms correct a biased camera pose.
Use Curie truth only for offline scoring, never as a calibration or training
input. Evaluate alternate registrations on identical frozen image predictions.

## Registered projection and decoder experiments

`python -m synoptic.sft_registration Y:\synoptic run63\best.pt registered.json --decoders`
requires the original `test1` Crabbots registration and result metadata.
It checks the recording digest, computes each frame's image logits once,
then compares the Parallax pinhole view against the registered radial camera.
The latter applies the inverse image registration and rejects locations past
the lens fold. The center variant projects a floor point 0.35 m toward the
camera from each hypothetical robot center (the Crabbots near-edge convention).
This is a geometry prior, not a fit to Curie labels.

| Same 10-epoch network | ≤1 m | ≤0.5 m | ≤0.25 m |
|---|---:|---:|---:|
| Pinhole | 4,854 | 1,995 | 540 |
| Registered radial | 5,462 | 2,726 | 955 |
| Registered radial + center | 5,831 | 4,510 | 1,825 |

The geometry change alone moved half-meter recall from 26.7% to 60.5%.
This compares two complete calibrations, not distortion alone. These are
still main-view anonymous proposals, not observed paths or identity accuracy.

With the same 65 Hopper caches, seed 42, 16 epochs, and radial + center:

| Additional flags | Selected epoch | Validation NLL | ≤1 m | ≤0.5 m | ≤0.25 m |
|---|---:|---:|---:|---:|---:|
| none | 16 | 1.8271 | 5,721 | 4,465 | 1,869 |
| `--san-diego` | 15 | 1.8223 | 5,600 | 4,288 | 1,752 |
| `--keystone` | 16 | 1.8415 | 5,845 | 4,544 | 1,847 |
| both | 15 | 1.8250 | 5,738 | 4,455 | 1,803 |

Keystone improved half-meter recall in both comparisons in this seed.
Adding one San Diego recording did not; validation NLL alone did not predict
transfer. Each run took 301–316 seconds for training and validation.
With `--decoders`, a local centroid plus a three-per-color proposal cap
gave 5,863/4,522/1,890 for keystone alone. Adding a two-step bidirectional
motion prior gave 5,518/4,418/1,933: better at 25 cm, worse at both larger
radii. The prior stays experimental. It never crosses phase boundaries.

Repeating the same factorial with `--seed 17` and `--seed 73` gives the
following means ± sample standard deviations across **three** seeds, in
percentage points (not uncertainty over new events):

| Additional flags | ≤1 m | ≤0.5 m | ≤0.25 m |
|---|---:|---:|---:|
| none | 75.99 ± 1.04 | 58.93 ± 0.91 | 24.74 ± 0.56 |
| `--san-diego` | 76.04 ± 0.83 | 58.48 ± 0.91 | 24.01 ± 0.46 |
| `--keystone` | 78.29 ± 1.26 | 60.55 ± 1.39 | 24.64 ± 0.44 |
| both | 77.13 ± 0.28 | 59.65 ± 0.08 | 24.28 ± 0.85 |

## Scaling and cross-recording evaluation

The `--limit 122` Hopper archive skipped QM36 (too short), leaving 121
recordings, 18,714 frames and 50,392 teacher targets. As before, exclude
QM45 before sampling and reserve QM80/118. Train on 119 recordings with
`--epochs 16 --seed 42 --keystone` (18,400 training images per epoch).
`--stride 2` learns four output phases per color followed by pixel shuffle;
`--context` adds a stride-16 branch. Compare recall, not NLL, across strides:
the number of output locations changes.

Run `sft_registration` separately for each `--key` (`2026cur_qm8`,
`2026hop_qm45`, `2026casnd_qm14`) and output file. The latter two require
the checkpoint's sibling manifest and the pinned 720p/1080p pairs from
the Bourne development replay; do not score a San Diego training run on
QM14. The rectified main crops require mapping the registered pixel through
the Parallax undistortion before sampling logits.

| Extra flags | Parameters | Train/validation seconds | ≤1 m | ≤0.5 m | ≤0.25 m |
|---|---:|---:|---:|---:|---:|
| none | 515,018 | 576 | 81.42% | 61.94% | 23.41% |
| `--stride 2` | 515,312 | 579 | 83.62% | 61.59% | 22.77% |
| `--context` | 893,882 | 623 | 81.87% | 62.23% | 23.13% |
| both | 894,176 | 626 | 83.58% | 61.20% | 22.62% |

Pooled radial-center counts use 7,458 Curie, 8,076 Hopper and 7,928
San Diego visible references. Hopper is same-event; all three are development
matches. The stride-two variant recovered more robots at 1 m in all three
matches, but fewer at 0.5 m on Curie and San Diego. No architecture switch
is implied by this one-seed comparison.

Repeats with seeds 17 and 73 yielded pooled means ± sample standard
deviations across the three seeds:

| Extra flags | ≤1 m | ≤0.5 m | ≤0.25 m |
|---|---:|---:|---:|
| none | 82.10 ± 1.59 | 62.19 ± 0.82 | 23.18 ± 0.42 |
| `--stride 2` | 83.24 ± 0.42 | 61.57 ± 0.23 | 23.07 ± 0.26 |
| `--context` | 82.82 ± 0.83 | 62.76 ± 0.48 | 23.38 ± 0.29 |
| both | 83.48 ± 0.50 | 61.16 ± 0.38 | 23.01 ± 0.49 |

## Final camera and training-duration controls

These runs use `--context` at the default stride, fixed Hopper validation
keys, 119 Hopper training recordings, and seeds 42, 17 and 73. The augmented
loader now drops supervision for points lost to a crop before any further
warp, so the keystone controls were retrained. `--lens` adds virtual radial
distortion and zoom in resized-image coordinates; this is independent of
the measured registration used for evaluation.

Example from the GPU project directory, with the expanded archive in `train`:

```bat
python -m synoptic.sft_pretrain train lens42 --epochs 16 --seed 42 --context --keystone --lens --validation-keys 2026hop_qm80 2026hop_qm118
python -m synoptic.sft_registration Y:\synoptic lens42\best.pt cur42.json --key 2026cur_qm8 --decoders
python -m synoptic.sft_registration Y:\synoptic lens42\best.pt hop42.json --key 2026hop_qm45 --decoders
python -m synoptic.sft_registration Y:\synoptic lens42\best.pt sd42.json --key 2026casnd_qm14 --decoders
```

The following numbers are mean anonymous proposal recall in percent over
three seeds, pooling the **same 23,462 visible samples** per seed. Each cell
reports 1 m / 0.5 m / 0.25 m. `maxima_roster` first removes nonmaximal
cells in a 5×5 neighborhood per color, then applies field-space suppression
and limits each color to three proposals. It does not read team numbers.

| Augmentation | Epochs | `radial_center` | `maxima_roster` |
|---|---:|---:|---:|
| Affine, reflection, exposure | 16 | 81.89 / 62.10 / 23.38 | 83.65 / 62.10 / 22.83 |
| + keystone | 16 | 82.82 / 62.73 / 23.55 | 84.70 / 62.69 / 23.09 |
| + keystone and lens | 16 | 83.25 / 62.86 / 23.36 | 84.91 / 62.82 / 22.96 |
| + keystone only | 32 | 81.38 / 61.67 / 22.93 | 83.27 / 61.72 / 22.43 |

The lens gain over keystone alone at 1 m with peak filtering was only
0.21 percentage points, smaller than the seed standard deviations (0.88
and 0.71). Doubling the training schedule did not improve transfer. For
coarse candidate generation the filtered decoder is worth testing further;
at 25 cm it loses recall. Do not interpret top-six recall as precision.

For multi-event comparisons **exclude San Diego from every evaluation arm**.
These means use only 15,534 visible Curie and Hopper samples per seed,
`radial_center` decoding, and keystone in every run:

| Additional training flags | Epochs | ≤1 m | ≤0.5 m | ≤0.25 m |
|---|---:|---:|---:|---:|
| none | 16 | 78.18 | 62.65 | 29.00 |
| `--lens` | 16 | 78.31 | 62.61 | 28.82 |
| `--san-diego` | 16 | 77.68 | 61.84 | 28.20 |
| `--san-diego --lens` | 16 | 77.79 | 62.11 | 28.33 |
| none | 32 | 76.36 | 61.36 | 28.17 |
| `--san-diego` | 32 | 76.41 | 61.36 | 28.42 |

One additional recording supplied less than 1% of training images. There
is no consistent benefit here from adding the recording once per epoch.
Do not expand to reserved events to balance this experiment. The archive,
pretraining and replay commands are research tools, not an event publisher.

## Color audit and inference-time averaging

`sft_diagnose` checks frozen replays against checkpoint digests, training
and validation splits, frame configuration, registration and the original
position counts. It assigns by distance **before** comparing alliance color.
The pooled recall denominator is visible robot samples, not proposals or
successful matches. Human annotations are used only for offline evaluation.
Each audit records SHA-256 hashes of the replays and checkpoints, reports
per-match groups, and pools counts at 0.25, 0.5 and 1 m. Pass decoder names
after `--decoders` to audit more than the default two. A color error is not
a team identification error rate: multiple robots wear the same color.

For the three separate lens runs with `maxima_roster`, 59,765 of 70,386
repeated samples matched within 1 m and 58,837 also had the right color.
Of the misses, 10,237 had no proposal within 1 m and 384 had a nearby
proposal assigned elsewhere. The main gap precedes color classification.

Train `lens17` and `lens73` as above with their respective seeds. In a
Windows command prompt, for the mirrored ensemble:

```bat
for %K in (2026cur_qm8 2026hop_qm45 2026casnd_qm14) do python -m synoptic.sft_registration Y:\synoptic lens42\best.pt both%K.json --key %K --decoders --ensemble lens17\best.pt lens73\best.pt --mirror
python -m synoptic.sft_diagnose Y:\synoptic lens42\best.pt both.json both2026cur_qm8.json both2026hop_qm45.json both2026casnd_qm14.json --ensemble lens17\best.pt lens73\best.pt
```

`--mirror` adds a horizontally flipped pass, reflecting the sampling
coordinates in image pixels rather than reversing the strided output.
`--ensemble` adds checkpoints, rescaling the grid for each output stride. Average projected
log probabilities before decoding. Use fresh output names for each variant.

| Lens, `maxima_roster`, 23,462 visible | Passes | ≤1 m | ≤0.5 m | ≤1 m and right color |
|---|---:|---:|---:|---:|
| Seed 42 | 1 | 85.29 | 63.72 | 83.94 |
| Seed 42 + mirror | 2 | 85.62 | 63.66 | 84.47 |
| Three seeds | 3 | 86.17 | 63.81 | 85.07 |
| Three seeds + mirror | 6 | 86.21 | 63.90 | 85.10 |

Mirroring the ensemble added only 10 matches within 1 m (20,227 vs
20,217) for twice the forward passes. Even with six passes, recall within
1 m was 83.11% near the ends (within 3 m of either end) vs 88.54% in the
middle. `radial_center` had slightly better half-meter recall with six
passes (64.08%) but lower one-meter recall (84.39%). These are development
results for anonymous proposals, not identity, precision or deployment speed.

Six-pass `maxima_roster` by match. The last two columns are median signed
proposal minus reference offsets among one-meter assignments, in meters.

| Match | Visible | ≤1 m | ≤0.5 m | ≤0.25 m | dx | dy |
|---|---:|---:|---:|---:|---:|---:|
| Curie Q8 | 7,458 | 81.44 | 60.79 | 24.31 | +0.065 | −0.145 |
| Hopper Q45 | 8,076 | 80.77 | 64.65 | 32.22 | +0.035 | −0.027 |
| San Diego Q14 | 7,928 | 96.24 | 66.06 | 14.67 | +0.274 | +0.133 |

San Diego has the highest one-meter recall but the lowest quarter-meter
recall. Its far half reaches just 6.00% at 0.25 m. Check camera alignment
and bumper-to-ground geometry against independent landmarks before scaling
the backbone again. Do not use these reference offsets as corrections.

### Projection cost

```bat
python -m synoptic.sft_profile lens42\best.pt lens17\best.pt lens73\best.pt
python -m synoptic.sft_profile lens42\best.pt lens17\best.pt lens73\best.pt --batch 1
```

RTX 5080, PyTorch 2.11.0+cu128, cuDNN 91900. Each cell is median milliseconds
**per batch** / peak PyTorch allocated MiB, including resident model and
input tensors. Timed 25 synchronized calls after five warmups, synthetic
640×240 RGB bytes on GPU and one 8,580-point grid per image. This isolates
`project_batch`; it excludes video, transfers, grid construction, decoder,
tracking and publication. It is not a match runtime or total GPU memory.

| Models / augmentation | Batch 1 | Batch 24 |
|---|---:|---:|
| Seed 42 | 5.15 / 20.4 | 8.82 / 407.4 |
| Seed 42 + mirror | 9.96 / 21.0 | 17.49 / 423.1 |
| Three seeds | 14.98 / 27.5 | 26.19 / 421.2 |
| Three seeds + mirror | 31.56 / 28.0 | 52.16 / 431.7 |

Keep the single pass as default. For offline comparisons where spatial
recall matters more than latency, use three seeds without mirroring.

## Mixing events within an update

```bat
python -m synoptic.sft_pretrain train blend42 --epochs 16 --seed 42 --context --keystone --lens --san-diego --san-diego-per-batch 2 --validation-keys 2026hop_qm80 2026hop_qm118
```

Instead of a separate San Diego pass, append two San Diego frames sampled
uniformly with replacement to each Hopper batch, including short batches.
This retains Hopper exposure but changes batch size and event frequency.
The seed-42 pilot took 718.4 s for 16 epochs; epoch 16 had the lowest
validation NLL (1.823) and counted 20,050 training frames with repeats.
Validation stayed at 314 Hopper frames. Do **not** score San Diego when
any checkpoint used that recording.

To reproduce the separate-pass models, replace `blend42` with `mixed42`
in the command above and omit `--san-diego-per-batch 2`. Repeat with seeds
17 and 73 and fresh output directories. For the six-model row:

```bat
set EXTRA=mixed17\best.pt mixed73\best.pt lens42\best.pt lens17\best.pt lens73\best.pt
for %K in (2026cur_qm8 2026hop_qm45) do python -m synoptic.sft_registration Y:\synoptic mixed42\best.pt hybrid%K.json --key %K --decoders --ensemble %EXTRA%
python -m synoptic.sft_diagnose Y:\synoptic mixed42\best.pt hybrid.json hybrid2026cur_qm8.json hybrid2026hop_qm45.json --ensemble %EXTRA%
```

The six-model audit had 12,587 one-meter matches, including 12,346 with
the correct alliance. Of the misses, 2,857 had no nearby candidate and
90 were contested. The within-batch pilot is not an ensemble member.

Curie and Hopper only (15,534 visible), no mirror, percent ≤1 m / ≤0.5 m:

| Lens training | `radial_center` | `maxima_roster` |
|---|---:|---:|
| Hopper, seed 42 | 78.87 / 63.44 | 80.05 / 62.26 |
| Separate San Diego pass, seed 42 | 77.07 / 61.59 | 77.87 / 60.49 |
| Within-batch mixing, seed 42 | 78.42 / 62.17 | 79.63 / 61.56 |
| Hopper, ensemble of three seeds | 79.45 / 63.71 | 81.09 / 62.76 |
| Separate San Diego pass, ensemble of three seeds | 78.80 / 62.97 | 80.10 / 61.88 |
| All six preceding ensemble members | 79.40 / 63.61 | 81.03 / 62.63 |

Mixing recovered some of the separate-pass loss in one seed, but neither
approach beat Hopper alone. Repeating one recording is not independent
event diversity. Keep Hopper-only training as the comparison baseline.

## Half-meter architecture study — Jan 1, afternoon

Primary metric: one-to-one anonymous recall at **0.5 m**, pooled across
23,462 visible robot samples in Curie Q8, Hopper Q45 and San Diego Q14.
These are repeatedly evaluated development matches, not independent tests.
No match-specific offsets, annotated training labels or blind events.
Every new training run used 119 Hopper recordings, validation on Q80 and
Q118, 16 epochs, batch 24, the existing machine agreement cache and
checkpoint selection by validation spatial loss. San Diego is evaluation only.

### Reproduce

In a Windows command prompt, with the preceding `train` cache and `lens`
baselines, run once per family. Replace `%S` with `%%S` in batch files.

```bat
set BASE=--epochs 16 --context --keystone --lens --validation-keys 2026hop_qm80 2026hop_qm118
for %S in (42 17 73) do python -m synoptic.sft_pretrain train wide%S %BASE% --seed %S --mixer wide
for %S in (42 17 73) do python -m synoptic.sft_pretrain train axial%S %BASE% --seed %S --mixer axial
for %S in (42 17 73) do python -m synoptic.sft_pretrain train photo%S %BASE% --seed %S --photometric
for %S in (42 17 73) do python -m synoptic.sft_pretrain train exchange%S %BASE% --seed %S --photometric --exchange
set OTHERS=exchange17\best.pt exchange73\best.pt photo42\best.pt photo17\best.pt photo73\best.pt axial42\best.pt axial17\best.pt axial73\best.pt
for %K in (2026cur_qm8 2026hop_qm45 2026casnd_qm14) do python -m synoptic.sft_registration Y:\synoptic exchange42\best.pt cross%K.json --key %K --raw-crop --boxes --decoders --trajectory --mirror --ensemble %OTHERS%
python -m synoptic.sft_diagnose Y:\synoptic exchange42\best.pt cross.json cross2026cur_qm8.json cross2026hop_qm45.json cross2026casnd_qm14.json --ensemble %OTHERS% --decoders box10_roster box10_spaced box10_spaced_smooth
```

Use new filenames each time. Omit `--mirror` to halve forward passes.
Add `--phases` to `sft_registration` for the four sub-stride crops.
For the three-model exchange run, set `OTHERS` to only the first two
checkpoints. The hashes in each replay and audit identify actual members.
Flags are opt-in; ordinary training still uses the residual pyramid.

### What changed

- Wide replaces the stride-8 and stride-16 residual blocks with depthwise
  7×7 convolutions and pointwise expansion (471,482 parameters). Axial
  uses successive row and column attention (710,714). Photo keeps the
  residual pyramid (893,882), adding exposure, color and blur augmentation.
  Exchange adds a second high/low feature exchange to Photo (1,081,370).
- `--raw-crop` skips rectification so the input matches the training
  crop. Apply radial projection and frame registration in distorted
  pixels. No pinhole baseline is reported in that mode. `--boxes` projects
  four rotations of a 90 cm square, averaging the bottom-center of the
  projected silhouettes. The digit in `box10` denotes a **10 cm clearance
  hypothesis**, not a measured property of a robot.
- `box10_roster` refines peaks locally, allowing up to three per color.
  `box10_spaced` changes minimum separation from 0.6 to 0.875 m.
  `--trajectory` also reports `_smooth` estimates: symmetric same-color
  candidate pairs up to three 10 Hz samples away refine the current
  location, never adding missing proposals or crossing phase boundaries.
  These use future frames and are not live measurements or team tracks.

### Ablations

Holding the three residual lens checkpoints fixed, 0.5 m recall for the
refined color-capped decoder was 63.97% with the rectified radial offset,
64.76% with raw pixels, 66.80% with raw pixels and an 8 cm silhouette,
and 67.35% with a 10 cm silhouette. The gain is not all architecture.

| Three-model ensemble, raw input | box10_roster ≤0.5 m | box10_spaced ≤0.5 m |
|---|---:|---:|
| Lens, three seeds | 67.35 | 67.51 |
| Wide, three seeds | 67.76 | 67.75 |
| Axial, three seeds | 67.75 | 67.42 |
| Lens + Wide + Axial, seed 42 | 68.17 | 68.22 |
| Lens + Wide + Axial, seed 17 | 68.74 | 68.67 |
| Lens + Wide + Axial, seed 73 | 66.38 | 66.39 |
| Photo, three seeds | 68.61 | 68.69 |
| Exchange, three seeds | 69.04 | 69.26 |

Other trials did not beat Exchange. `--stride 2 --detail` fuses the
stem with a learned upsampling head: 61.41% with the original rectified
roster decoder at seed 42, 63.54% paired with stride-4 Lens. With
`--center`, target teacher box midpoints and project both rims using
15 cm bumper height. The residual/wide/axial center trio at seed 42
reached 65.41% at 4 cm clearance. Mixing with their bottom-anchor
counterparts reached 66.61% at 8 cm. Center runs require `--boxes` and
explicit box decoder names during audit. Integrating score mass over
a half-meter disk instead of selecting sharp peaks also lost recall.

### Temporal estimates and inference cost

| Ensemble | Passes | Frame ≤0.5 m | Smoothed ≤0.5 m | Smoothed ≤1 m |
|---|---:|---:|---:|---:|
| Photo × 3 | 3 | 68.69 | 68.98 | 88.23 |
| Exchange × 3 | 3 | 69.26 | 69.43 | 88.38 |
| Exchange × 3, mirrored | 6 | 69.24 | 69.49 | 88.38 |
| Exchange × 3, four sub-stride phases | 12 | 69.18 | 69.36 | 88.36 |
| Exchange × 3, four phases and mirror | 24 | 69.21 | 69.37 | 88.38 |
| Exchange + Wide + Axial, seed 42 | 3 | 68.80 | 69.19 | 88.08 |
| Exchange + Wide + Axial, seed 17 | 3 | 68.86 | 69.20 | 88.54 |
| Exchange + Wide + Axial, seed 73 | 3 | 67.65 | 67.94 | 87.60 |
| Exchange + Wide + Axial × 3 seeds | 9 | 69.05 | 69.32 | 88.76 |
| Exchange 42 + Photo 17 + Axial 73, mirrored | 6 | 68.57 | 68.84 | 88.60 |
| Exchange + Photo + Axial × 3 seeds | 9 | 69.49 | 69.73 | 88.93 |
| Same, mirrored | 18 | 69.57 | 69.74 | 89.11 |

All rows use `box10_spaced`. The last row's smoothed half-meter recalls
were **62.39% Curie, 75.62% Hopper, 70.67% San Diego**. Without smoothing,
16,323 of 23,462 matched at 0.5 m; 16,159 also matched alliance color.
Mirroring the nine models barely helped; use the unmirrored nine for
offline comparisons or three Exchange models when compute is limited.
Pass counts omit grid construction, video and decoding. The earlier
projection timings are for the original residual models only.

At three passes, none of the same-seed Exchange + Wide + Axial trios
beat three Exchange seeds. At nine passes, replacing Wide with Photo
added 98 smoothed half-meter hits (16,263 → 16,361). Across these 12
configurations, smoothing `box10_spaced` added 37–92 net hits. It was
the highest-recall decoder in 11 runs. For the seed 73 trio, smoothed
`box10_roster` led by 24 hits. These are comparisons on the same three
development matches, not independent trials.

### Where the architecture mix helped

Smoothed half-meter hit counts by match, with the same decoder and
reference samples. The last two columns split the change from three
Exchange seeds to the unmirrored nine by reference field y (`near`
below 4.035 m, `far` otherwise). Use `matches` → match key →
`box10_spaced_smooth.groups` → group → `matched_0.5` in the audits.

| Match | Visible | Exchange × 3 | Nine | Nine mirrored | Δ near | Δ far |
|---|---:|---:|---:|---:|---:|---:|
| Curie | 7,458 | 4,635 | 4,636 | 4,653 | −6 | +7 |
| Hopper | 8,076 | 6,160 | 6,100 | 6,107 | −63 | +3 |
| San Diego | 7,928 | 5,495 | 5,625 | 5,603 | +132 | −2 |
| Total | 23,462 | 16,290 | 16,361 | 16,363 | +63 | +8 |

San Diego's near half accounts for more than the entire pooled gain.
Its far half still had only 55.69% recall with nine unmirrored models,
versus 83.66% near. At 0.25 m the pooled ranking also reversed: three
Exchange seeds matched 6,681 samples versus 6,559 for the unmirrored
nine and 6,567 with mirroring.

### Paired half-meter audit and projection timing

For each frozen replay, compare the same 23,462 reference samples before
and after smoothing. In the `sft_diagnose` command above, replace the
decoder list with `--paired --decoders box10_spaced box10_spaced_smooth`.
`paired_0.5.pooled` counts hits only after smoothing (gained), only before
(lost), in both, or in neither. These are anonymous location matches.

| Ensemble | Gained | Lost | Both | Neither | Net | Smoothed hits |
|---|---:|---:|---:|---:|---:|---:|
| Exchange × 3 | 312 | 271 | 15,978 | 6,901 | +41 | 16,290 |
| Exchange + Photo + Axial × 3 seeds | 315 | 258 | 16,046 | 6,843 | +57 | 16,361 |
| Same, mirrored | 314 | 274 | 16,049 | 6,825 | +40 | 16,363 |

Smoothing improved the total on all three matches for each ensemble,
but many individual hits were lost. Mirroring added just two net hits
after smoothing, despite adding 19 before smoothing.

| Ensemble | Batch 1 (ms) | Batch 24 (ms) |
|---|---:|---:|
| Exchange × 3 | 21.11 | 36.82 |
| Exchange + Photo + Axial × 3 seeds | 61.73 | 93.30 |
| Same, mirrored | 129.39 | 190.04 |

RTX 5080 median per **batch**, 25 synchronized calls after five warmups.
Checkpoint hashes matched the audits. This times `project_batch` on
synthetic GPU inputs with an existing grid, not end-to-end video analysis.
With `OTHERS` set to the eight additional checkpoints above, run:

```bat
for %B in (1 24) do python -m synoptic.sft_profile exchange42\best.pt exchange17\best.pt exchange73\best.pt --batch %B
for %B in (1 24) do python -m synoptic.sft_profile exchange42\best.pt %OTHERS% --batch %B
```

The best anonymous recall remains below the proposed 85% half-meter identity target even
before identifying teams. Curie is the largest remaining localization
gap. Evaluate camera geometry against independent landmarks before
increasing ensemble size. Do not select per-match clearance using labels.

## Single-pass and frozen-feature experiments

Two separate questions: do pretrained image features transfer to real FRC
localization, and can a single network recover both centers and footprint
angles from calibrated views? The following are development probes, not
release tests. The peer report of 60–120 seconds per match has not been
verified on these inputs or hardware.

### Frozen dense features

[DINOv2](https://arxiv.org/abs/2304.07193) with
[registers](https://arxiv.org/abs/2309.16588) supplies context while
the convolutional branch preserves fine bumper detail. A 14-pixel patch
can cover much of a distant robot. Strip CLS and register tokens, resample
patch features at the stride-eight convolution centers, and train the
adapter and Exchange network, not the transformer. This hybrid is **not**
a single encoder. The frozen weights are included in the training checkpoint;
restoration requires Transformers but does not contact the Hub.

Use `transformers==5.19.0` and the local `config.json` and `model.safetensors`
from [facebook/dinov2-with-registers-small](https://huggingface.co/facebook/dinov2-with-registers-small/tree/0d9846e56b43a21fa46d7f3f5070f0506a5795a9).
The trainer records the weights SHA-256. Use the raw-crop box replay above,
initially without mirroring, phases or an ensemble.

```bat
python -m synoptic.sft_pretrain ..\sft-data01\train register42 --epochs 16 --seed 42 --context --keystone --lens --validation-keys 2026hop_qm80 2026hop_qm118 --photometric --exchange --dino ..\sft-foundation01
```

Alternatives worth isolating: [DINO-S/8](https://arxiv.org/abs/2104.14294)
for finer patch spacing, [Perception Encoder](https://arxiv.org/abs/2504.13181)
for spatial features from intermediate layers, and
[AnyUp](https://arxiv.org/abs/2510.12764) for image-guided upsampling.
Upsampling cannot establish that an unreadable number was observed.

### Single-pass pose feasibility

[VFA](https://arxiv.org/abs/2112.03471) reports joint detection and orientation
on mobile robots; [MVM3Det](https://arxiv.org/abs/2109.10473) separates
position proposals from orientation estimation. The first probe borrows
the joint prediction idea, **not** the full voxel architecture. It batches
all available views through one shared encoder and fuses their features
on one field plane by a visibility-masked mean. Camera dropout and
order-independent pooling follow the motivation of
[Bringing Generalization to Deep Multi-View Pedestrian Detection](https://arxiv.org/abs/2109.12227).
One dense field decoder predicts center likelihood and `(cos 4θ, sin 4θ)`
without a crop or second model pass.

```bat
python -m synoptic.sft_pose pose42
python -m synoptic.sft_pose location42 --weight 0
python -m synoptic.sft_pose wide42 --wide
python -m synoptic.sft_pose varied42 --varied
python -m synoptic.sft_pose isolated42 --isolated
```

These commands use **synthetic square rings only**, six per scene, on an
8 × 4 m patch with two affine cameras. Stress increases shear, compresses
the image vertically and adds blur and noise. Evaluate 128 fresh scenes
with one and two views; use at most six separated peaks and match unused
centers within 0.5 m. Report known angles and hits within 10° against
**all** 768 targets; median and p90 errors are conditional on a matched
center and resultant magnitude ≥0.5, not calibrated confidence.

Angles increase from field +x toward +y, modulo 90°. This symmetry-aware
encoding is related to [Phase-Shifting Coder](https://arxiv.org/abs/2211.06368).
It cannot distinguish front from back or recover turret aim. Never use
swerve velocity as heading. [H2RBox-v2](https://arxiv.org/abs/2304.04403)
suggests a follow-up consistency loss under field-plane rotations and
reflections; [PoseRBPF](https://arxiv.org/abs/1905.09304) motivates retaining
multiple temporal hypotheses rather than forcing one. Real angular accuracy
requires independent reference evidence absent from the position fixtures.

`--varied` cycles through five severities from clean to stressed during
training, keeping the random scene and dropout sequence fixed. The
obstructed evaluation additionally masks 24 of 128 columns in camera one
and shifts camera two's registration by two vertical pixels. Neither
intervention occurs during training.

The first residual run was perfect on clean rings but unreliable under
shift: two stressed views yielded 509/768 half-meter hits and only
154/768 within both tolerances. All 509 passed the angle magnitude gate
despite a 17.68° median error. A high resultant alone is not a safe
publication gate. With obstruction and registration bias those counts
fell to 381 and 112. Reloading the checkpoint reproduced the original
clean and stress results exactly.

Seed 42, 2,000 updates. Each entry is half-meter hits / hits also within
10° of the square axis, out of 768. A dash means orientation was not trained.

| Training | Stress 1 view | Stress 2 views | Obstructed 1 view | Obstructed 2 views |
|---|---:|---:|---:|---:|
| Location only | 690 / — | 716 / — | 532 / — | 636 / — |
| Joint | 418 / 140 | 509 / 154 | 362 / 104 | 381 / 112 |
| Isolated yaw | 689 / 222 | 715 / 192 | 532 / 150 | 636 / 107 |
| Joint, wide | 707 / 197 | 741 / 200 | 555 / 150 | 658 / 177 |
| Joint, varied | 768 / 755 | 768 / 762 | 674 / 591 | 763 / 618 |
| Joint, varied, late | 767 / 763 | 768 / 766 | 654 / 586 | 767 / 674 |

Varied training covers the stress distribution, so those gains show
adaptation, not extrapolation. On unseen obstruction with two cameras,
687/768 targets passed the location and angle availability gates; median
error was 4.08° and p90 was 9.96° on those 687 only. The same checkpoint
reproduced every count and quantile on reload. These idealized rings
do not model real robot bodies, overlapping bumpers or perspective.
`--isolated` instead shares the camera encoder but trains the yaw branch
on detached field features, to test whether yaw gradients harm localization.

`--varied --late` applies the same shared field network separately to
each projected view in one batch. A zero-initialized scalar gate per
cell learns to weight center logits and circular vectors together across
supported views. This tests whether keeping edges separate until after
pose estimation helps when camera registration disagrees. The single-view
control uses the same learned weights; no second inference pass is needed.
On the obstructed pair this improved joint hits by 56, with median
axis error 2.60° and p90 7.77° among 724 available estimates. With only
the obstructed first view, detection lost 20 hits and joint hits fell by
five. Reload reproduced all six conditions. Do not assume this trade-off
will carry over to real cameras.
Seed 17 with early fusion reached 767 / 681 on the same obstructed
pair, verified on reload. That seed change alone exceeds the 56-hit
late-fusion gain at seed 42; compare paired seeds before selecting a gate.
Late fusion at seed 17 produced 767 / 653 (−28 joint hits), verified
on reload. The direction of the effect is not stable across seeds.

`python -m synoptic.sft_pose front42 --varied --directed` instead
tests full-circle direction **only on synthetic rings with an explicit
cyan front edge**. Train a first harmonic instead of the fourth, removing
the cue independently with probability 0.25 and targeting zero resultant
on unmarked rings. Test the same stressed scenes with and without cues.
For the latter report false headings over the entire six-proposal budget,
including unmatched peaks, not angular accuracy. A real robot is not
assumed to have such a cue; this does not determine real front direction.

Seed 42: 757/768 stressed and 538/768 obstructed two-view samples
met both 0.5 m and 10°; 767 and 586, respectively, were located with
a reported heading. Neither the one- nor two-view unmarked control
produced a heading. Reload reproduced all eight initial conditions.
Two additional stress tests change only the cue: a yellow edge instead
of cyan, or opposite cyan edges in the two cameras. The latter has no
consistent direction, so every reported heading counts as unsupported.
The cyan-only checkpoint found every yellow-marked center but abstained
on all 768 headings with either view count. It reported four unsupported
directions on conflicting pairs. `--vary-cue` alternates cyan and magenta
during training while retaining yellow as an unseen cue. The deterministic
cycle preserves scene generation and camera dropout across paired runs.
The two-color checkpoint still abstained on all yellow cues and reported
ten unsupported directions on conflicting pairs. It achieved 747/768 and
538/768 joint hits on the stressed and obstructed cyan pairs, respectively.
Reload reproduced the metrics. `--color-invariant` tests a different
assumption: sort RGB channels independently at each pixel before the
pose encoder. This retains intensity and saturation but discards hue.
Apply only to the pose probe, never the alliance-color detector. Restore
`FieldPose` with the saved `color_invariant` flag (absent means false).
Sorted channels transferred to yellow (756/768 joint hits with both
cameras), with 752 on stressed cyan and 561 under obstruction. No
unmarked directions were reported, but 51/768 conflicting pairs got
unsupported headings. This is cue transfer, not a reliable conflict test.

`--directed --late` now reports a second evaluation of the same weights,
`veto`: reject a heading if any supported camera vector of norm ≥0.5
points more than 90° away from the fused direction. Leave center logits
untouched. This comparison uses the existing per-view vectors, not a
second encoder pass at deployment. Cameras with no support have no vote.

| Late directed pose, two cameras | Stressed | Obstructed | Yellow | Unsupported on conflict, before → after veto |
|---|---:|---:|---:|---:|
| RGB, seed 42 | 737 | 627 | 0 | 1 → 1 |
| Sorted channels, seed 42 | 749 | 689 | 753 | 5 → 5 |
| Sorted channels, seed 17 | 743 | 695 | 740 | 43 → 7 |

Each column uses 768 synthetic targets. The first three require both
0.5 m and 10°; unmarked controls produced no headings. The veto changed
only seed 17's conflict result. All checkpoints were reloaded. Sorting
improved transfer on this synthetic color shift, but opposing cues still
produced unsupported estimates. Never infer a real robot's front from
bumper geometry alone.

### Single-encoder feature alignment

`--guided` on `sft_pretrain` replaces only the final nearest-neighbor
upsampling in Exchange. Four groups of coarse channels learn independent
sampling displacements from fine and coarse features, limited to one
coarse cell per axis. Zero initialization gives bilinear interpolation
aligned to the original stride-eight centers. Compare to Exchange with
identical augmentation, seed and decoder; no extra image passes.

For a faster comparison on the three development matches, restrict the
replay to the two prespecified box10 decoders. No test-time mirroring,
sub-stride shifts or ensembling. Only the second decoder uses adjacent
frames. Both reuse one neural network pass per image.

```bat
set MODEL=exchange42\best.pt
for %K in (2026cur_qm8 2026hop_qm45 2026casnd_qm14) do python -m synoptic.sft_registration Y:\synoptic %MODEL% single%K.json --key %K --decoders --raw-crop --boxes --trajectory --spaced-only
python -m synoptic.sft_diagnose Y:\synoptic %MODEL% single.json single2026cur_qm8.json single2026hop_qm45.json single2026casnd_qm14.json --paired --decoders box10_spaced box10_spaced_smooth
```

Seed-42 Exchange reproduced all per-match diagnostics from unrestricted
replay. Of 23,462 visible samples, 15,934 were localized within 0.5 m
independently (67.91%); smoothing gained 333 and lost 276, reaching
15,991 (68.16%). These are anonymous locations, not team assignments.

### Seed-42 comparisons on the three real development recordings

Matched the source metadata, training and validation splits, seed, batch
size, 16 epochs and augmentation flags across the four training manifests.
The DINOv2 checkpoint was selected by validation NLL (epoch 16), not by
the position fixtures. Frozen weights SHA-256:
`78e7f952c5af83cf6da38f08ff52b062bbe00c1adf39c4c7e0361969f27abae7`.
The original training run predates the stricter local model-type and
missing-key checks; all 224 weights loaded. No foundation weights are
needed separately to replay `best.pt`.

| Model | Independent ≤0.5 m | Smoothed ≤0.5 m | Smoothed ≤1 m | Curie / Hopper / San Diego smoothed ≤0.5 m |
|---|---:|---:|---:|---:|
| Exchange | 15,934 (67.91%) | 15,991 (68.16%) | 87.27% | 4,598 / 6,033 / 5,360 |
| Exchange + frozen DINOv2 | 16,075 (68.52%) | 16,147 (68.82%) | 87.78% | 4,673 / 5,881 / 5,593 |

DINOv2 improved pooled half-meter recall, but lost 152 smoothed hits
on Hopper and 80 quarter-meter hits overall. It does not replace the
nine-model benchmark. Its smoothing gained 332 and lost 260 half-meter
hits. Evaluate other seeds before attributing the gains to pretraining.

`--mixer strip` is a single-encoder alternative combining the split-channel
depthwise bands of [InceptionNeXt](https://arxiv.org/abs/2303.16900) with
the global response normalization idea from
[ConvNeXt V2](https://arxiv.org/abs/2301.00808). It is not a pretrained
implementation of either architecture. Use the register42 command above
with `--mixer strip` or `--guided` **instead of** `--dino` and its directory,
and a fresh output directory for each.

### Adding DINOv2 to the three Exchange seeds

Use `exchange42\best.pt` as primary and append
`--ensemble exchange17\best.pt exchange73\best.pt register42\best.pt`
to both the spaced-only replay and diagnosis commands above. Use fresh
output paths. No mirroring. All three baseline checkpoint hashes matched
the earlier Exchange audit.

| Configuration | Independent ≤0.5 m | Smoothed ≤0.5 m | Smoothed ≤1 m |
|---|---:|---:|---:|
| Exchange ×3 | 16,249 | 16,290 (69.43%) | 20,735 |
| Exchange ×3 + register42 | 16,412 | 16,470 (70.20%) | 20,854 (88.88%) |

Smoothing gained 323 and lost 265 for the four-model mix. Compared with
three smoothed Exchange seeds, adding the hybrid gained 75 on Curie and
121 on San Diego but lost 16 on Hopper. This beats the previous mirrored
nine-model result by 107 half-meter hits, not at 1 m. This is an ensemble
development result, not single-pass accuracy or evidence of event transfer.

The Hopper deficit is concentrated at the field ends (within 3 m of
either end): −16 hits there and no net change in the middle. Grouped
separately by field half, the changes are −13 near and −3 far. These
are overlapping summaries, not a causal explanation. The San Diego
gain was mostly in the middle (+109) and near half (+105).

`--dino-layers 4 8` adds the outputs of transformer blocks 4 and 8
to the final register-free patch representation in the same forward
pass. Normalize each intermediate token across channels and concatenate
before the learned adapter. This probes whether earlier, more spatially
detailed features improve localization. Omit the flag for final-only
checkpoints.

`sft_diagnose` also reports consecutive half-meter misses for each
visible reference robot on the 10 Hz development grid. Count both the
longest run and the total missed samples in runs of at least ten.
Hits, visibility gaps and segment boundaries end a run. Team labels
link reference samples only; matching predictions is still anonymous.

| Model | Missed samples in runs ≥10, independent | Smoothed |
|---|---:|---:|
| Exchange42 | 3,925 | 4,115 |
| register42 | 3,819 | 3,930 |
| register17 | 3,962 | 4,050 |
| register73 | 3,985 | 4,054 |
| register ×3 (42, 17, 73) | 3,714 | 3,793 |
| Strip17 | 4,126 | 4,249 |
| Strip73 | 4,232 | 4,379 |
| Strip42 + register42 | 3,620 | 3,746 |
| Exchange + register + Strip, seed 42 | 3,546 | 3,684 |
| Exchange + register + Strip, seed 17 | 3,845 | 3,910 |
| Exchange + register + Strip, seed 73 | 3,738 | 3,814 |
| Combined seed 42 and 17 groups | 3,664 | 3,788 |
| Guided Exchange42 | 3,768 | 3,910 |
| DINO layers 4, 8 and final, seed 42 | 3,933 | 4,056 |
| Strip Exchange42 | 3,768 | 3,866 |
| Exchange ×3 | 3,751 | 3,912 |
| Exchange ×3 + register42 | 3,635 | 3,740 |
| Exchange ×3 + register42 + guided42 | 3,645 | 3,736 |
| Exchange ×3 + register42 + strip42 | 3,616 | 3,724 |

For the four-model mix, smoothing recovered 58 net hits but increased
the number of samples in sustained misses by 105. The longest run
remained 190 samples on San Diego (19 seconds). Aggregate recall alone
would hide this failure. The independent decoder is preferable for
this particular reliability measure.

Guided Exchange42 reached 68.48% independently and 68.65% smoothed
at 0.5 m (88.46% smoothed at 1 m). Compared with register42 it had
fewer sustained misses but lower pooled half-meter recall. The fast
two-decoder replay matched the full 30-decoder Exchange42 run exactly
on both retained prediction streams and counts across all three matches.
Adding guided42 to the four-model mix lost 26 smoothed half-meter hits
(16,444; 70.09%) for only nine extra 1 m hits. Keep the smaller mix.

`--mixture` on registration averages the exponentiated projected log
scores rather than their logs. Keep identical support (every model must
cover the point) and return log scores to the existing decoders. This
tests whether a strong minority detection can survive a confident miss
from another model. Replays without this flag use the original reduction.
With Exchange ×3 + register42, probability averaging lost 161 smoothed
half-meter hits and increased samples in sustained misses by 66. Retain
log averaging.

**Strip42** reached 16,150/23,462 (68.83%) with one encoder pass and
no temporal estimates, 16,184 (68.98%) smoothed. Adding it to Exchange
×3 + register42 reached 16,439 (70.07%) and 16,502 (70.34%),
respectively. The latter reached 20,917 (89.15%) at 1 m. Of the 32
net smoothed half-meter gains, Hopper contributed +46, Curie −1 and
San Diego −13. This small pooled improvement is not consistent across
recordings and does not establish an event-general advantage.

Adding DINO layers 4 and 8 to the final representation yielded 16,042
independent and 16,117 smoothed half-meter hits (68.37% and 68.69%).
Smoothed recall reached 71.47% on San Diego but fell to 59.81% on Curie.
The final-layer-only register42 had higher pooled recall and fewer
sustained misses under both decoders.

The second register seed (17) reached 68.01% independent and 68.40%
smoothed. Combining just Strip42 and register42 reached 69.64% and
69.94%, with 89.05% at 1 m smoothed. This two-model alternative lost
92 smoothed half-meter hits versus the five-model mix but incurred only
four additional samples in sustained misses before smoothing.

**Reliability trade-off.** Exchange42 + register42 + Strip42 reached
16,416 independent and 16,474 smoothed half-meter hits (69.97%, 70.22%).
Compared with the five-model peak, this trio lost 28 smoothed half-meter
hits, gained 55 one-meter hits (89.39%) and had 40 fewer samples in
sustained misses. The independent trio had the fewest such samples in
this comparison. Seed 17's trio scored 69.18% and 69.49%; averaging
the two trios scored 69.98% and 70.28% with more sustained misses than
seed 42 alone. Strip17 reached 67.80% and 68.06%, below register17;
register73 reached 67.93% and 68.24%. Do not infer a reliable winner
between individual architectures from seed 42.

Strip73 completed 16 epochs, with the lowest validation NLL at epoch
14 (1.81715). It reached 15,694 independent and 15,720 smoothed hits
at 0.5 m (66.89%, 67.00%). The seed-73 trio recovered 547 independent
hits (69.22%) and cut sustained-miss samples by 494 relative to Strip73.
It reached 69.50% smoothed (88.52% at 1 m). Across seeds 17, 42 and 73,
the trio beat the corresponding Strip model on both half-meter recall
and sustained misses with either decoder. This tests seed sensitivity
on the same recordings, not generalization to new events.

Three frozen DINOv2 register seeds reached 16,218 independent and
16,306 smoothed half-meter hits (69.12%, 69.50%). Relative to the
heterogeneous seed-42 trio, the smoothed register ensemble gained 70
hits on San Diego but lost 59 on Curie and 179 on Hopper. The reliability
advantage of the heterogeneous trio over the five-model mix was also
site-dependent: 94 fewer sustained-miss samples on Curie, but 33 more
on Hopper and 21 more on San Diego after smoothing.

With Strip73 training concurrently, `sft_profile` on the RTX 5080
measured 17.30 ms for Strip42, 105.93 ms for register42, 143.91 ms
for the heterogeneous seed-42 trio and 177.07 ms for the five-model
mix. These are median projected inference times per synthetic batch
of 24 without mirroring (25 synchronized calls after five warmups),
not end-to-end video throughput or uncontended latency.

After training exited, the same benchmark gave:

| Model | Median ms / batch | Peak allocated MiB | Median ms with mirror |
|---|---:|---:|---:|
| Strip42 | 13.92 | 491 | 28.07 |
| register42 | 77.54 | 646 | 156.06 |
| Seed-42 trio | 103.90 | 657 | 209.46 |
| Five-model mix | 129.18 | 661 | 258.77 |

Peak allocation is for the unmirrored call. For a single-pass latency
budget, Strip42 is worth retaining as a baseline, but its seed spread
argues against replacing the more reliable trio on speed alone.

On the independent four-model replay, the nearest proposal was within
0.75 m on 1,029/1,312 sustained missed San Diego samples, compared with
421/1,526 on Curie and 267/797 on Hopper. The longest San Diego miss
had median nearest-proposal error 0.60 m (median signed x offset +0.58 m).
Nearest is not a one-to-one assignment and can be the wrong robot.
This pattern warrants checking registration and anchor bias separately
from missing detections, not applying label-derived corrections.

## Evening specialist experiments

Two separate challenges motivate new models rather than more passes
through Strip42. The first is ambiguity between the lower edge of a
bumper and the center of its visible silhouette. The second is static
field clutter that resembles a robot. Neither experiment corrects
coordinates from evaluation labels.

```bat
set BASE=--epochs 16 --seed 42 --context --keystone --lens --validation-keys 2026hop_qm80 2026hop_qm118 --photometric --exchange --mixer strip
python -m synoptic.sft_pretrain ..\sft-data01\train dual42 %BASE% --dual
python -m synoptic.sft_pretrain ..\sft-data01\train foreground42 %BASE% --foreground
```

- **Dual:** One encoder with a second residual head for silhouette
  centers. Transform both teacher anchors together, minimize the mean
  of supported anchor losses, then average their log probabilities at
  *different* image coordinates for the same field cell. Require both
  projections to be valid. Use `sft_registration --boxes`; a plain RGB
  forward call returns only the bottom head. The joint validation NLL
  is not directly comparable to single-head NLL.
- **Foreground:** An additional convolutional stem sees signed and
  absolute differences from a recording-specific temporal median of up
  to 31 evenly spaced RGB samples. Apply identical augmentations to the
  image and its background. Use the RGB stream too: stationary robots
  can be absorbed into the median. This is one pass per frame **after**
  an offline recording summary, not causal inference. Camera movement
  can create spurious differences. No plate crosses recording splits.

Compare independent and smoothed `box10_spaced` half-meter recall,
one-meter recall and sustained misses against Strip42 on the same three
development recordings before considering combinations. Use the paired
audit and the `--raw-crop --boxes --decoders --trajectory --spaced-only`
replay. Inference timing excludes background estimation.

Dual42 completed 16 epochs (best joint validation loss 1.8299 at
epoch 15). Independent half-meter hits fell from 16,150 to 15,823,
with 4,182 sustained misses versus 3,768. Smoothing recovered 44 hits
but increased sustained misses to 4,359. San Diego gained 80 independent
hits while Curie lost 264 and Hopper lost 143. Do not replace Strip42.

**Far-half specialist:** Strip42 found 6,341/10,317 far-half references
within half a meter versus 9,809/13,145 near-half. San Diego shows the
largest gap (53.6% versus 81.0%). These are field halves, not measured
object sizes. Test `haar42 %BASE% --haar` for small-edge loss: a separate
branch processes all four 2×2 Haar bands per RGB channel before merging
at stride two. No extra frames or camera calibration needed. Compare
far-half hits, total hits and sustained misses; geometry and occlusion
remain alternative explanations.

**Foreground42** finished 16 epochs. At 0.5 m, 16,539 independent
hits (70.49%) beat Strip42 by 389 and the previous five-model smoothed
peak by 37. Hits improved on all three recordings (+159, +123, +107);
340 of the 389 net gains were on the near half. Independent one-meter
recall reached 90.15% with 3,446 samples in sustained half-meter misses,
100 fewer than the independent seed-42 trio. Smoothing added 30 hits
(70.62%) but 118 more sustained-miss samples. Prefer the independent
decoder for reliability pending replication. “Independent” here only
describes decoding: the reference plate uses frames across the recording.

Holding the checkpoint fixed, `--plate-samples 5` uses five evenly
spaced recording frames and scores 69.82% independent (3,544 sustained
miss samples). `--plate-samples 0` sets the reference equal to each
input, zeroing differences: 59.20% (5,897). This is an out-of-distribution
stress test, not a retrained RGB baseline. Keep the default 31;
do not silently zero the input for short or missing recordings.

Foreground42 with additional seed-42 checkpoints via `--ensemble`:

| Additional models | 0.5 m independent / smooth | 1 m independent / smooth | Sustained misses independent / smooth |
| --- | --- | --- | --- |
| Strip | 71.09 / 71.39% | 91.01 / 91.08% | 3,332 / 3,435 |
| DINO registers | 71.25 / 71.51% | 90.44 / 90.50% | 3,345 / 3,458 |
| Strip + DINO registers | 71.16 / 71.58% | 90.67 / 90.71% | 3,370 / 3,449 |

The third encoder added only 17 smoothed half-meter hits over the DINO
pair. The independent Strip pair had fewer sustained misses and higher
one-meter recall than either DINO combination. Differences here are
descriptive, not independent event-level evidence.

Haar42 completed all 16 epochs but only reached 67.19% independent
(67.39% smoothed). It recovered 34 additional far-half samples over
Strip42 (6,375 hits), losing 421 near-half samples and increasing
sustained misses to 4,140. Do not promote it.

### A second model for contradictory orientation cues

The analytic veto catches opposite headings but two markers 90° apart
can still produce a confident, unsupported intermediate heading. Train a
small convolutional classifier on local per-camera evidence magnitudes
and dot products from the frozen late pose model. The guard is invariant
to camera order and common heading rotations, cannot add a heading, and
leaves the location channel and single-camera cells unchanged. Synthetic
training mixes consistent, quarter-turn and opposite markers within
each scene. The test controls use one conflict type throughout a scene.

```bat
python -m synoptic.sft_guard ..\sft-veto17\sft-veto17\pose.pt guard17.pt --conservative --evaluation-seed 19317
```

Repeat with pose seed 42; guard training seed 42, 500 steps. Equal
loss weights initially eliminated both types of false reports on test
seed 19027 but reduced obstruction hits to 531/768 and 576/768.
`--conservative` weights conflict examples at 0.1 and varies the
occluder location and calibration drift. Paired test seed 19317,
768 robots per condition, analytic veto alone → veto plus guard:

| Pose seed | False 90° conflict headings | False 180° conflict headings | Joint 0.5 m/10° stress | Joint obstructed |
| --- | --- | --- | --- | --- |
| 17 | 731 → 19 | 18 → 7 | 732 → 732 | 680 → 676 |
| 42 | 758 → 24 | 13 → 12 | 738 → 738 | 655 → 654 |

These are artificial marked squares, not real heading evidence.
Abstention is the desired outcome when the views contradict one another.

### Foreground replication and reference reliability

Foreground17 finished 16 epochs, selecting epoch 15. Against Strip17
it gained 769 independent half-meter hits (+321 Curie, +305 Hopper,
+143 San Diego) and cut sustained misses by 716. For replay with multiple
checkpoints, every foreground model shares the recording's median plate.

| Foreground seeds / views | 0.5 m independent / smooth | 1 m independent / smooth | Sustained misses independent / smooth |
| --- | --- | --- | --- |
| 17 | 71.08 / 71.33% | 90.25 / 90.30% | 3,410 / 3,513 |
| 17 with mirror | 71.43 / 71.79% | 90.66 / 90.66% | 3,299 / 3,385 |
| 17 + 42 | 71.78 / 72.03% | 91.03 / 91.05% | 3,211 / 3,299 |
| 17 + 42 with mirror | 72.24 / 72.45% | 91.26 / 91.28% | 3,099 / 3,204 |

The pair beats the mirrored single model at the same number of encoder
passes. Mirroring the pair costs four passes; do not present that as
single-pass accuracy.

For stationary or poorly sampled scenes, test `--foreground --plate-gate
--vary-background` with the same seed-42 setup. A small learned gate
modulates the difference branch locally, starting at ordinary additive
fusion. During training only, replace the background by the current
frame for 1/8 of samples, and replace a random quarter of patches in
another 1/4 of samples. Compare 31, 5 and zero reference samples to
separate routine accuracy from sensitivity to lost differences.

Foreground73 completed 16 epochs. Its 16,833 independent half-meter
hits improved on Strip73 by 1,139 (+442/+339/+358), with 1,146 fewer
sustained misses. Foreground beat the same-seed Strip on all nine
recording × seed comparisons (three recordings, not nine events).

| Foreground seeds / views | 0.5 m independent / smooth | 1 m independent / smooth | Sustained misses independent / smooth |
| --- | --- | --- | --- |
| 73 | 71.75 / 72.05% | 91.03 / 91.04% | 3,086 / 3,117 |
| 73 + 17 + 42 | 72.36 / 72.65% | 91.54 / 91.58% | 3,093 / 3,178 |
| 73 + 17 + 42 mirrored | 72.61 / 72.86% | 91.62 / 91.64% | 3,109 / 3,152 |

Try transferring the trio's agreement into one fresh foreground
student via `--teachers` and the three best checkpoints. Average
frozen logits on the same augmented training pairs, adding spatial
KL to point NLL on supported alliance planes only. Require identical
training and selection sets and input metadata, and record teacher
digests. Validation, reported training NLL and inference exclude the
distillation term; the deployed student contains no teacher weights.

**Gated42** finished 16 epochs. Independent 0.5 m results:

| Plate | Foreground42 | Gate + variation | Gate sustained misses |
| --- | --- | --- | --- |
| 31 samples | 70.49% | 68.84% | 3,758 |
| 5 samples | 69.82% | 68.61% | 3,754 |
| Zero differences | 59.20% | 66.04% | 4,358 |

Training for missing differences recovered 1,605 hits in the zero
control, but lost 388 on normal footage. Keep the original Foreground
model for offline use. Strip42 without any plate (68.83%) still beats
the gated model with no differences. These runs cannot separate the
gate effect from augmentation or establish actual stationary recall.

**Temporal consensus** on Foreground73: two-sided extrapolation gained
10 independent half-meter hits net (−1/+8/+3), reaching 71.79%, but
increased samples in sustained misses from 3,086 to 3,101. Do not
replace independent decoding.

**Obstruction specialist:** Train Foreground with seed 73 and `--posts`
on the same split. Half the training images in expectation receive
opaque vertical posts 5–16 pixels wide, shared by RGB and background,
without using target locations. Selection still uses clean validation
NLL. Compare both models on normal replays and with `sft_registration
--posts` (12 gray columns every 96 pixels, beginning at column 42).
Check independent half-meter hits and sustained misses on both. This
stress test cannot establish performance behind real field structures.

**Student42** completed 16 epochs, selecting epoch 16 (validation NLL
1.7867). Independent half-meter recall reached 71.08% (16,676 hits),
90.87% at one meter, with 3,445 sustained misses. This adds 137 hits
over Foreground42 but saves only one sustained miss sample. Compared
with Foreground73, Curie/Hopper/San Diego changed by −157/−69/+69.
Smoothing reached 71.37% but raised sustained misses to 3,561. Keep
Foreground73 as the single-pass development reference.

Combining Student42 with Foreground73 reached 72.14% / 91.86%
independent (3,159 sustained misses). Adding Student42 to the entire
trio instead reached 72.46% / 91.83% (3,123 sustained misses). Neither
justifies extra passes for the primary objective.

RTX 5080 projection microbenchmark (PyTorch 2.11.0+cu128, cuDNN
91900, batch 24, five warmups, 25 synchronized repetitions) using
`sft_profile` on Foreground73, 17 and 42 in that order:

| Paths | Median ms/batch | Peak allocated MiB |
| --- | ---: | ---: |
| 73 | 18.48 | 691.6 |
| 73 mirrored | 37.07 | 707.6 |
| Trio | 55.66 | 704.1 |
| Trio mirrored | 111.49 | 715.1 |

Synthetic CUDA crops and coordinates; excludes decoding, plate creation,
registration grid construction, peak extraction and tracking. The
mirrored trio costs about six times the projection time for 0.86
percentage points more independent half-meter recall.

### Partial front cues in two cameras

On synthetic scenes where only one camera sees the front marker,
averaging can dilute a usable heading. Test an optional classifier
on the frozen per-camera vectors, trained to detect exactly one cue
using 400 updates. The same two-camera pass supplies its inputs.
Only select a strong vector (norm ≥0.65) opposite a weak one (<0.3)
when fusion is below threshold and not vetoed. Never change a location
or replace a reported heading.

```bat
python -m synoptic.sft_selector ..\sft-veto17\sft-veto17\pose.pt ..\sft-guard02\guard17.pt selector17.pt
```

Repeat for pose 42. With synthetic evaluation seed 21031 and 768
robots per condition, guarded baseline → selector:

| Pose | Joint 0.5 m/10°, first cue only | Second only | False 90° | False 180° |
| --- | --- | --- | --- | --- |
| 17 | 383 → 681 | 345 → 648 | 25 → 29 | 3 → 6 |
| 42 | 591 → 709 | 608 → 696 | 25 → 29 | 6 → 10 |

No headings on fully unmarked controls. Forcing the classifier to
always accept while retaining the vector thresholds achieved identical
partial-cue counts and only one additional false opposite heading
across both seeds. Thus the default classifier has little demonstrated
value over those thresholds. Test `--conservative --threshold .95`
with occlusion, registration drift and reduced positive loss weight.

That conservative configuration reproduced baseline counts exactly
on seeds 21031 and 21197. On 21197, lowering its threshold to .5
added 552/233 joint hits pooled over the two partial-cue conditions
for poses 17/42, but also 2/5 additional false headings pooled over
the two conflict conditions. The original selector at .995 added
403/175 hits and 2/1 false headings. Keep the guard alone for now.
`sft_selector.restore(pose_path, selector_path)` verifies the pose
digest and reloads both classifier heads and the saved threshold.
These synthetic experiments cannot establish real orientation accuracy.

### Posts73 — new single-pass development reference

Foreground73 with `--posts` finished 16 epochs; clean validation
selected epoch 14 (NLL 1.8654). Remote checkpoint
`sft-posts73/sft-posts73/best.pt`, SHA-256
`20da7936644c0d9989d70c1d897514e42ef9ad494a9cb6b108455c2ff9272016`.
Train with `--epochs 16 --seed 73 --context --keystone --lens
--validation-keys 2026hop_qm80 2026hop_qm118 --photometric --exchange
--mixer strip --foreground --posts`. Do **not** add `--posts` to
normal registration; that flag adds the synthetic stress condition.

On the same 23,462 visible development samples (anonymous positions,
not team identities), two separate clean replays returned identical
per-match and pooled reports. Independent Posts73 gained 146 hits
within half a meter, 228 within one meter, and reduced samples in
miss streaks of at least ten by 112 relative to Foreground73. Correct
alliance-color hits within half a meter increased from 16,558 to 16,682.

| Replay | 0.5 m | 1 m | Sustained misses |
| --- | ---: | ---: | ---: |
| Foreground73 | 71.75% | 91.03% | 3,086 |
| Posts73 | 72.37% | 92.00% | 2,974 |
| Posts73 consensus | 72.40% | 92.00% | 2,973 |
| Posts73 smoothed | 72.82% | 92.00% | 3,021 |
| Posts73 mirrored | 72.54% | 91.81% | 3,072 |
| Posts73 + Student42 | 72.28% | 92.11% | 3,138 |
| Posts73 + Foreground73 | 72.72% | 92.04% | 2,990 |
| Same pair smoothed | 73.12% | 92.01% | 3,024 |
| Posts73, five plate frames | 71.40% | 91.14% | 3,228 |
| Posts73, zero differences | 53.93% | 69.53% | 7,296 |
| Foreground73, synthetic posts | 67.75% | 89.07% | 3,780 |
| Posts73, synthetic posts | 69.63% | 89.12% | 3,548 |

Prefer the independent decoder and a 31-frame plate for offline
recordings. Posts73 took 18.42 ms per 24 crops (691.6 MiB peak) in
the same RTX 5080 projection benchmark, not end-to-end latency.
Consensus added only eight hits and needs future frames. Use Strip42
as the no-plate comparison rather than forcing zero differences.

Gains were not universal: clean half-meter hits changed by +113,
+79, −46 on Curie, Hopper and San Diego. The longest San Diego miss
grew from 189 to 190 samples. Under synthetic posts, Curie lost 80
hits while Hopper and San Diego gained 245 and 277. Verify on
another training seed before treating the augmentation as reliable.
No blind event or human orientation labels were used.
