# Synoptic V21 video benchmark

For the later opt-in worker, see [component decisions, per-stage results
and open contributor tasks](benchmarks/2026-12-29/). That experiment used a
different speed profile, checkpoint set and scoring grids. Keep its results
separate from the V21 numbers below.

**Current baseline: Synoptic V21**, using the standard Crabbots backend
(`903736e`) without Parallax or a hybrid solver.
These are rescored full-video exports, not results from the fresh reruns.
Use `--crabbots` to score on the V1h 10 Hz grid. Match each tick to one
native track frame (exact, then previous or next by one source frame).
Include coasting unless marked measured-only.

|Match (samples)|Correct ≤1 m|Correct ≤0.5 m|Wrong ≤1 m|Measured-only ≤1 m|V1h ≤1 m|
|---|---:|---:|---:|---:|---:|
|Curie QM8 (7,458)|92.42%|72.47%|0.94%|79.79%|84.33%|
|CASND QM14 (7,928)*|99.56%|63.61%|0.00%|95.60%|97.10%|
|Hopper QM45 (8,076)*|98.07%|84.73%|0.21%|90.19%|84.31%|

Curie has five annotated teams. V21 got 604 more samples right
than V1h and halved wrong calls (140 → 70), but had fewer correct
measured-only samples (5,951 vs 6,124). The inclusion of estimated
positions matters. *CASND and Hopper remain provisional: their video
fingerprints differ from the annotations. Exclude both from validation.*

## Earlier hybrid experiments (V1–V20)

**V1h raised Curie QM8 clip accuracy from 63.7% to 87.1% within 1 m.**
Wrong calls fell from four to three. Most of the gain came from merging
overlapping camera detections: a closer unnamed duplicate could otherwise
win a spatial match over a named robot. The evaluator is unchanged.
No model is validated for release.

## Full Curie QM8 video

Fresh inference over 1,600 frames at 10 Hz, with independent autonomous
and teleop solves. Counts below use all 7,458 visible annotation samples
on that grid. This is not the 889-sample clip test or a blind event.

|Variant|Correct within 1 m|Within 0.5 m|Wrong within 1 m|Measured-only 1 m|
|---|---:|---:|---:|---:|
|V1|4,381 (58.7%)|3,535|142|4,381|
|V1d|5,878 (78.8%)|4,677|148|5,878|
|V1h|6,289 (84.3%)|5,003|140|6,124|
|V1i reject conflicting identities|6,105 (81.9%)|4,859|66|5,946|
|V1j require both supporting solvers|5,364 (71.9%)|4,365|36|5,365|
|V1k abstain within 0.3 s of conflict|5,790 (77.6%)|4,613|35|5,649|

V1h recovered 1,908 correct samples over V1, but 1.88% were wrong.
V1k reduced wrong calls to 0.47% at the cost of 499 correct samples.
Neither meets the 95% within 1 m target. Wrong-call fractions here are
sample rates, not a timing study. Measured-only scores rematch spatially
after removing estimates, so they need not be lower.

## Full-match sampling rate

V1h correct / wrong within 1 m on the same 10 Hz evaluation grid per
match, including estimates. Higher inference rates hurt Curie: wrong calls
rose from 140 to 642. Keep 10 Hz as the baseline. Hopper and CASND have
unverified video alignment and are diagnostic only.

|Match (samples)|10 Hz|20 Hz|30 Hz|
|---|---:|---:|---:|
|Curie QM8 (7,458)|84.33% / 1.88%|78.21% / 7.94%|76.13% / 8.61%|
|Hopper QM45 (8,076)|84.31% / 4.97%|84.27% / 5.49%|82.80% / 6.19%|
|CASND QM14 (7,928)|97.10% / 0.58%|96.01% / 1.17%|pending|

## V1 follow-up: same clips, same evaluation grid

|Variant|QM8 1 m / 0.5 m / wrong|QM8 measured-only 1 m|QM14 1 m / 0.5 m / wrong*|
|---|---:|---:|---:|
|V1 baseline|566/452/4|566|805/503/2|
|V1a S1 on TrOCR abstentions|546/440/20|546|803/502/0|
|V1b + bracketed identity|546/440/20|546|803/502/0|
|V1c + short gap estimates|561/451/20|546|821/518/0|
|V1d V1 + camera consolidation|721/565/4|721|828/540/2|
|V1e + short gap estimates|736/577/4|723|846/556/2|
|V1f + motion smoothing before gap repair|747/584/3|733|849/564/0|
|V1g + main-only solver confirmation|764/600/3|750|849/564/0|
|V1h + temporal support for larger corrections|774/610/3|760|849/564/0|
|V1i conflict rejection|736/575/3|724|849/564/0|
|V1j strict agreement|612/499/2|612|827/545/0|
|V1k temporal conflict rejection|682/531/3|672|849/564/0|

V1h still left 59 unnamed and 53 missed on QM8. Extra OCR alone raised
wrong calls fivefold, so V1d–h branch from V1, not V1c. Measured-only
excludes interpolated rows but includes filtered detections.

## Original architecture comparison

Counts: **correct within 1 m / correct within 0.5 m / wrong team within 1 m**,
including estimated positions. Each row is a different pipeline, not a
training checkpoint or a parameter sweep.

|Version|Architecture|Curie QM8 (889)|CASND QM14 (856)*|
|---|---|---:|---:|
|V1|Crabbots detections → Parallax team paths|566/452/4|805/503/2|
|V2|Parallax detections → Crabbots tracklets|228/70/19|643/427/0|
|V3|Merged detections, TrOCR|230/176/2|534/398/0|
|V4|S1 reads + appearance carryover|277/193/0|584/422/0|
|V5|Dual OCR + appearance carryover|274/189/3|583/421/0|
|V6|Tracklet graph|248/174/27|601/437/0|
|V7|Bidirectional stitching + interpolation|168/116/17|509/378/0|
|V8|Velocity and acceleration gates|179/131/0|509/379/0|
|V9|Motion-based gap reconstruction|105/75/0|453/342/0|
|V10|Joint roster assignment|343/269/25|634/492/0|
|V11|Camera agreement weighting|368/284/22|640/497/0|
|V12|Regional detector selection|250/184/33|517/346/8|
|V13|Geometry first, appearance for identity|362/278/34|648/495/3|
|V14|Cross-camera appearance prototypes|362/278/34|648/495/3|
|V15|Beam association|334/243/17|637/494/1|
|V16|Main-camera centre correction|368/274/44|556/385/6|
|V17|Three-frame position smoothing|333/260/34|621/480/0|
|V18|Iterative camera registration|349/272/22|584/420/0|
|V19|Spatial disagreement penalty|330/253/26|618/479/0|
|V20|Regional weighting, correction, smoothing, registration, penalty + beam|381/308/3|604/427/0|

RTX 5080, fresh detections and crop inference with existing calibrations.
For clip tests, each match supplied three independent six-second windows at 10 Hz starting
at auto +3 s and teleop +42 s and +105 s. All versions shared the same
180 source frames per match. Score visible annotations within two source
frames; never feed annotations into tracking. The two clip tables are
development comparisons, not full matches or blind tests.

\* **Provisional only.** CASND video and labels match their archived hashes
and share FPS and frame count, but the encode fingerprints differ. Scored
separately on the annotation grid without verified alignment. Exclude from
validation. Curie uses an approved encode; a fresh CLI rerun matched every score.
