# 16 matches from 16 regions with marked robots • December 31, 2026

One random qualification match from each of 16 regions, with every visible
robot marked at 12 random moments. Use them to see whether a frozen version
holds when the event, the camera and the broadcast change.

**The marks were made by an AI agent looking at the pictures. No person has
checked them.** Treat a surprising result as a reason to look at the picture first.

| Region | Match | Region | Match |
|---|---|---|---|
| Turkey | 2026tuis5_qm11 | Mid-Atlantic | 2026njski_qm1 |
| Colorado | 2026cosp_qm28 | New England | 2026ctwat_qm54 |
| Indiana | 2026inmis_qm61 | Peachtree | 2026gagai_qm5 |
| Israel | 2026isde2_qm44 | Brazil | 2026brsp_qm29 |
| Michigan | 2026mibro_qm58 | Pacific Northwest | 2026orwil_qm18 |
| Australia | 2026ausc_qm30 | North Carolina | 2026ncpem_qm17 |
| South Carolina | 2026schop_qm27 | Chesapeake | 2026vache_qm20 |
| China | 2026cnsh_qm27 | Quebec | 2026qcmo_qm5 |

## Check it

From the repository root, without video, GPU or network:

```sh
python benchmarks/2026-12-31/check.py
python benchmarks/2026-12-31/check.py --tracks 2026tuis5_qm11 PATH/tracks.csv
```

The first command scores the positions in `tracks/` with `synoptic.evaluate`
and compares them with [results.csv](results.csv). The second scores your own
`tracks.csv` of the same video.

## Results

All 16 matches together, 886 marks in play time:

| Version | Right ≤1 m | Wrong ≤1 m | Unnamed | Missed | Right ≤0.5 m |
|---|---:|---:|---:|---:|---:|
| Vision Scout | 794 (89.6%) | 2 | 82 | 8 | 749 (84.5%) |
| Vision Scout with Crabbots' camera | 789 (89.1%) | 1 | 83 | 13 | 735 (83.0%) |
| Vision Scout with Crabbots' detectors | 796 (89.8%) | 1 | 86 | 3 | 757 (85.4%) |
| Crabbots | 832 (93.9%) | 6 | 31 | 17 | 804 (90.7%) |
| Vision Scout, best guesses | 870 (98.2%) | 8 | 0 | 8 | 814 (91.9%) |
| Vision Scout with Crabbots' camera, best guesses | 860 (97.1%) | 13 | 0 | 13 | 795 (89.7%) |
| Vision Scout with Crabbots' detectors, best guesses | 875 (98.8%) | 8 | 0 | 3 | 831 (93.8%) |

- **Unnamed** means that the tool was not sure and gave no name. The best
  guesses fill these in. Crabbots gives no separate guesses.
- **Not the same start.** Vision Scout and the version with Crabbots' detectors got
  help by hand with the screen layout and the camera where they needed it. Crabbots
  set up its own camera in all 16 matches.
- **With Crabbots' camera** Vision Scout needed no camera or layout made by hand,
  and was nearly as good. One match (2026orwil_qm18) was refused at first and counts
  with a small repair of the lens formula, made before its score was known. In Brazil
  the start time came from Crabbots too.
  [How to run it](../../experimental/vision-scout-camera/README.md).
- **Versions:** [Vision Scout](https://github.com/jonathannorris/frc-vision-scout)
  `f8e478d`, and Crabbots Scout by FRC 12126 at `903736e` with its public models
  at `340fade`, default settings.
- **Turkey and Peachtree are easy:** only three robots play in each.

## The main camera

[camera-check.md](camera-check.md) shows how `--check-camera` does on these matches.

## How the marks were made

- **Choice** — regions, events and matches by lot. Turkey and Pikes Peak in
  Colorado were asked for. Events in the published training lists of the tools
  were left out. Lists that are not public could not be checked.
- **Order** — all marks were locked with a checksum before any tool looked for
  robots in the video. Three names were corrected afterwards, after another look
  at the video. They carry `name_corrected_after_the_test_from`.
- **What is marked** — the middle of the robot's bumper ring, in pixels of the
  1920 × 1080 picture (`uv`). `partly_hidden` marks count too. `estimated` and
  `unknown` do not.
- **Meters** — `field_xy` is the mark put on the floor with the camera in
  [cameras.json](cameras.json), at a height of 0.12 m.

## Limits

- **One match per region** says little about a region.
- **Moments, not tracks.** They cannot show how long a swap lasts.
- **The cameras were fitted by the same agent.** Vision Scout's results use them,
  so camera errors do not show there. Crabbots and the version with its camera do
  not use them.
- **Mid-Atlantic starts before its video.** `start_frame` is set to 0. The match
  began about 0.6 seconds earlier.
- **After tuning on them,** count them as development matches.

## Sources and license

Match lists, teams and video links come from [The Blue Alliance](https://www.thebluealliance.com).
The files here hold times, positions and team numbers, and no pictures or video.
They are offered under AGPL-3.0. Synoptic has no license file yet.
