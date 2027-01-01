# Zebra tracks as true positions • January 1, 2027

Zebra MotionWorks put radio tags on robots at some events from 2019 to 2024.
[The Blue Alliance](https://www.thebluealliance.com) has the tracks of 3167 matches
from 46 events: all six robots, ten times a second, also when no camera sees them.
This folder says which of them can be trusted, how to correct them, and what they
show about a tracker and about filling gaps.

**The marks and cameras were made by AI agents. No person has checked them.**
The tracks themselves are not in this folder.

## Check it

From the repository root, with NumPy and SciPy and
[your own key](https://www.thebluealliance.com/account) for The Blue Alliance:

```sh
TBA_KEY=... python benchmarks/2027-01-01-zebra/fetch.py local/zebra --marked
python benchmarks/2027-01-01-zebra/check.py local/zebra
```

That compares five matches with [results.csv](results.csv). Without `--marked` all
3167 are fetched, about 120 MB. Then these repeat the rest:

```sh
python benchmarks/2027-01-01-zebra/trust.py local/zebra     # events.csv and matches.csv
python benchmarks/2027-01-01-zebra/gaps.py local/zebra      # gaps.csv
```

## Which to trust

A third: 1053 of 3167 matches. [matches.csv](matches.csv) has each match with the
rules it breaks, [events.csv](events.csv) each event with its grade and correction.

| Grade | Events | Matches trusted |
|---|---:|---:|
| **A** good as it comes, no corner of the field off by more than 0.5 m | 18 | 560 of 1404 |
| **B** only with the correction of its event | 12 | 493 of 931 |
| **C** not as true positions, among them five of the eight 2024 events | 16 | 0 of 832 |

A match counts when all six robots have readings 90 % of the time, the recording is 145
to 200 s long and starts moving within 20 s, with at most 5 jumps, 1 % of readings outside
the field, 3 s of robots inside each other, and 30 s of filled stretches of at most 5 s
each. These rules were written down before any video was opened.

What is wrong in the data:

- **Filled gaps count as readings.** A robot can have 100 % and still be a straight line
  for 16 seconds.
- **Most events are shifted or stretched** against the cleanest one of their year, by up
  to 1.35 m in the worst corner. The error stays nearly the same through an event.
- **2024waahs is broken:** all robots lie in an X.
- **Time 0 is not always the start of the match.** At some 2024 events the recording
  starts minutes earlier.

## How to read them

Zebra counts in feet, with x = 0 at **red's** wall and y = 0 at the side **away** from the
scoring table. [zebra.py](zebra.py) turns this into Synoptic's metres and applies the
correction:

```python
import zebra
seconds, positions, teams = zebra.load("local/zebra", "2023wabon_qm15")
field = zebra.apply(zebra.event_correction("2023wabon_qm15"), zebra.to_field(zebra.measured(positions), "2023wabon_qm15"))
```

`measured` takes out the filled stretches and the readings around jumps. In
`2022wasno` y runs the other way, and its correction contains that.

## Do they fit the video?

128 robots were marked by eye in five matches, before any track was drawn. Distance from
mark to track, middle value and what 90 % stay within:

| Match | Marks | As it comes | Corrected per event | Corrected with marks of other moments |
|---|---:|---:|---:|---:|
| 2023orsal_qm39 | 26 | 0.54 / 0.97 m | 0.37 / 0.70 m | 0.34 / 0.57 m |
| 2023wabon_qm15 | 30 | 0.61 / 1.23 m | 0.36 / 0.78 m | 0.25 / 0.61 m |
| 2023nyli2_qm72 | 20 | 0.50 / 0.84 m | 0.50 / 0.84 m | 0.31 / 0.53 m |
| 2024orsal_qm27 | 29 | 0.43 / 0.76 m | 0.37 / 0.66 m | 0.36 / 0.57 m |
| 2024orwil_qm66 | 23 | 0.29 / 0.62 m | 0.29 / 0.62 m | 0.25 / 0.46 m |
| **All** | **128** | **0.44 / 0.97 m** | **0.37 / 0.77 m** | **0.30 / 0.57 m** |

- **The names fit.** At 127 of 128 marks the robot's own track is the nearest of its
  alliance. At two marks the number read by eye was wrong, seen after another look at the
  video. They carry `name_corrected_after_the_test_from`.
- **All five are stretched along the field,** by 5 to 13 %, the cleanest events too. The
  correction per event cannot see that, because it only compares events.
- **Use the tracks for distances of a metre, not for less than half a metre.**

[marks/](marks) has the marks (pixels of the 1920 × 1080 picture, and metres), the camera in
the form of `synoptic.camera_check.View`, the video second at which Zebra's time is 0, and
the correction from all marks of the match (`track_to_field`).

## What they show about a tracker

Crabbots on three matches, compared ten times a second over the whole match:

| Match | Followed | Right | Wrong | Filled positions over 1 m off |
|---|---:|---:|---:|---:|
| 2024orwil_qm66 | 93.8% | 93.3% | 0.1% | 26.9% of 173 s |
| 2024orsal_qm27 | 93.0% | 92.6% | 0.1% | 7.0% of 76 s |
| 2023wabon_qm15 | 99.8% | 77.6% | 3.2% | 0% of 10 s |
| **Mean, seconds added up** | **95.5%** | **87.9%** | **1.1%** | **20.1% of 259 s** |
| the same with `--fill-gaps` | 95.7% | 88.2% | 1.1% | 12.9% of 247 s |

- **Marks by eye flatter a tracker.** At the marked moments of these matches it follows
  99 % of the robots. Only robots that are seen can be marked.
- **Its seen positions are good.** The filled ones are where it is off.
- **One long mix-up** in 2023wabon_qm15: two robots that stand side by side, one with the
  other's number from second 5 to 37 of the video.
- **Given by hand:** the camera, the teams, the start second and a mask over the score
  bar. The 2023 season was added with Crabbots' own tool.

## What they show about filling gaps

Gaps cut at random out of the trusted tracks, filled with the straight line and with the
curve of `--fill-gaps`, drawn through the whole gap. Mean distance, and share of the time
over 1 m:

| Gap | 2019 to 2022, line | curve | 2023 and 2024, line | curve |
|---|---:|---:|---:|---:|
| 2 s | 0.29 m, 2% | 0.27 m, 1% | 0.33 m, 4% | 0.29 m, 1% |
| 3 s | 0.41 m, 9% | 0.37 m, 6% | 0.50 m, 14% | 0.42 m, 8% |
| 5 s | 0.65 m, 22% | 0.60 m, 19% | 0.87 m, 32% | 0.74 m, 26% |
| 8 s | 0.94 m, 34% | 0.89 m, 31% | 1.43 m, 46% | 1.26 m, 42% |
| 12 s | 1.26 m, 45% | 1.21 m, 42% | 2.11 m, 57% | 1.92 m, 53% |

- **What counts is the time to the nearest sighting.** [gaps.csv](gaps.csv) has it. At
  2 to 2.5 s the curve is over 1 m off for a third to a good half of the time. That is why
  `--fill-gaps` publishes nothing further away.
- **The matches of 2019 to 2022 were used to choose that limit,** those of 2023 and 2024
  were not. The three matches above had been seen before the option was written.
- **Nothing changed at the [16 region matches](../2026-12-31/README.md) of 2026:** 869 of 886
  marks followed, 832 right and 6 wrong, with and without the option. Only 38 of these
  marks fall on a filled robot.
- **In one complete run with video** (2026cosp_qm28) corner cameras saw the robot at 102
  places where line and curve differ. The line was 1.00 m off there, the curve 1.02 m. So
  the gain in the cut gaps did not show there.

## Limits

- **Five videos.** All other matches were judged by their numbers alone.
- **The rules are strict.** Many matches that fail still have good stretches or five good
  robots.
- **The errors add up.** The track, the camera and the mark together are about 0.3 m, so
  the tracker table says nothing below half a metre.
- **One tracker on three matches,** with cameras made by hand. This does not say how good
  it is on those seasons.
- **Cut gaps are easier than real ones.** In a video a robot vanishes for a reason, and its
  last seen place can be wrong too.
- **Rights** to the tracks and the videos were not checked. Ask before you publish
  something trained on them.

## Sources and license

- Tracks, teams and video links: [The Blue Alliance](https://www.thebluealliance.com),
  recorded by Zebra MotionWorks. The lists here are made from them.
- Crabbots Scout by FRC 12126 at `903736e` with its public models at `340fade`. Its
  positions are in [tracks/](tracks), ten a second. None of its code is here.
- Our files are offered under AGPL-3.0. Synoptic has no license file yet.
