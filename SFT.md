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
