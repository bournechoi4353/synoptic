# A camera for each part of a match (experimental draft)

**A draft. Nothing in Synoptic calls this.** One camera for a whole match is wrong
as soon as the broadcast changes its main picture. `stretches.py` finds the parts in
which the picture stands still and lets Crabbots set up a camera for each of them.

The code was made by AI agents.

```sh
python experimental/camera-stretches/stretches.py RUN VIDEO \
    --config CRABBOTS/config.yaml --keypoints CRABBOTS_MODELS/keypoints/v3b/best.pt
python -m unittest discover -s experimental/camera-stretches
```

`RUN` is the folder of a finished run with `--check-camera`. The first command needs
Crabbots' environment, its checkout and this repository on `PYTHONPATH`, and
`FRCTRACK_DATA`. The second needs only NumPy.

## How it works

1. Once a second the main picture is laid on the one the run's camera was set on
   (`synoptic.camera_check.register`).
2. A new part starts when the floor has moved by more than the limits of the camera
   check, in two readable seconds in a row that agree with each other.
3. Parts shorter than 3 seconds are dropped.
4. Crabbots' own setup and tag search run on each part, unchanged.

The result is `RUN/stretches.json`. Between two parts, while the camera moves, there is
no camera.

## What it was tested on

Two matches, both seen before the script was written:

| Match | Parts found | Off with one camera | Off with one per part |
|---|---|---:|---:|
| 2026capoh_qm27, camera turned once | 0:07 to 1:55, 2:02 to 2:49 | 0.05 m, then 1.12 m | 0.05 m, 0.06 m |
| 2026pncmp_qm97, starts full screen | 0:08 to 0:15, 0:16 to 2:50 | 3.30 m, then 0.02 m | 0.03 m, 0.02 m |

"Off" is the middle distance on the floor to a camera set by hand. The cameras and the
numbers are in [benchmarks/2027-01-01](../../benchmarks/2027-01-01/README.md).

It took 36 to 57 seconds to find the parts and 16 to 29 seconds per camera, on the
processor.

## What is missing

- **No tracker uses the result.** Both would need the right camera at the right time,
  and one path over all parts. In the benchmark the parts were joined by hand.
- **No test for false alarms** on matches whose picture stays the same.
- **No camera while the picture moves.** A camera that turns all the time would give
  no parts at all.
- **Parts come to the second.** A change can be up to a second away from where a part
  ends.
- **The reference cameras were made by AI agents,** and no person has checked them.

## Sources and license

- It calls functions of [Crabbots Scout](https://github.com/team12126/crabbotsStrategyModel)
  by FRC 12126, version `903736e`, AGPL-3.0, with its public models at `340fade`. None of
  its code is copied here.
- Our files are offered under AGPL-3.0. Synoptic has no license file yet.
