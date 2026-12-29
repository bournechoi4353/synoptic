# Video benchmark — V1–V20

**V1 led both sets of clips.** On Curie QM8 it located the right team within
1 m on 63.7% of visible samples. Of the other 323 samples, 253 were unnamed,
66 missed and 4 wrong. V20 reduced wrong calls by one but lost 185 correct
ones. Next test: keep V1's assignments and recover unnamed robots using
corroborating reads over longer windows. No model meets release criteria.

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
Each match supplied three independent six-second windows at 10 Hz starting
at auto +3 s and teleop +42 s and +105 s. All versions shared the same
180 source frames per match. Score visible annotations within two source
frames; never feed annotations into tracking. These are development clips,
not full matches, blind tests or comparisons against unmodified baselines.

\* **Provisional only.** CASND video and labels match their archived hashes
and share FPS and frame count, but the encode fingerprints differ. Scored
separately on the annotation grid without verified alignment. Exclude from
validation. Curie uses an approved encode; a fresh CLI rerun matched every score.
