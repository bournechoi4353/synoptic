# Two district matches with marked robots • December 30, 2026

Two matches from events outside the current development set, with the visible
robots marked at 40 random moments each. Use them to check a frozen version on
broadcasts it was not tuned on.

**The marks were made by an AI agent looking at the pictures. No
person has checked them.** Treat a surprising result as a reason to look at
the picture first.

| | 2025txcle_qm37 | 2026milsu_qm60 |
|---|---|---|
| Event | FIT District Space City, Friendswood, Texas | FIM District LSSU, Michigan |
| Game | 2025 Reefscape | 2026 Rebuilt |
| Video | [cH20cOWP7F8](https://www.youtube.com/watch?v=cH20cOWP7F8) | [VmY33N69x_Y](https://www.youtube.com/watch?v=VmY33N69x_Y) |
| Frames | 4,801 at 29.97 per second | 12,865 at 60 per second |
| Marks that count | 201 | 224, of which 218 in play time |
| ... of these partly hidden | 55 | 62 |
| Hidden or a guess, not counted | 13 | 3 |
| Robot not found | 26 | 13 |

## Check it

From the repository root, without video, GPU or network:

```sh
python benchmarks/2026-12-30/check.py
python benchmarks/2026-12-30/check.py --tracks 2025txcle_qm37 PATH/tracks.csv
```

The first command scores the positions in `tracks/` with
`synoptic.evaluate` and compares them with [results.csv](results.csv).
The second scores your own `tracks.csv` of the same video.

## How the marks were made

- **Choice of matches** — drawn with a fixed random seed from ordinary regional
  and district events, weeks 1 to 6. Events named in the published training
  lists or documents of Vision Scout, Parallax and Crabbots were left out
  first. Crabbots' full training list is not public, so these events could
  still be in it.
- **Choice of moments** — 40 per match, at random, at least 2 seconds apart.
- **Order** — all marks were finished and locked with a checksum before any
  tool had run on these videos. They have not been changed since.
- **What is marked** — the middle of the robot's bumper ring, in pixels of the
  1920 × 1080 picture (`uv`). Names come from the bumper number, with a look at
  1 second before and after.
- **What counts as visible** — enough of the robot is in view to place that
  middle by eye. `partly_hidden` marks count too, but are less exact.
  `estimated` is a hidden robot or a guess, and `unknown` a robot that was not
  found. Your scorer skips both.
- **Meters** — `field_xy` is the mark put on the floor plan with the camera in
  [cameras.json](cameras.json), at a height of 0.12 m. Axes follow contract v1.

## Limits

- **Moments, not tracks.** They cannot show wrong-team time, the length of a
  swap or what happens between two moments.
- **Two matches** say little about how results differ from event to event. They
  are a small start on the 5 to 10 events in the roadmap.
- **They are unseen only once.** After tuning on them, count them as
  development matches.
- **The cameras were fitted by the same agent.** At known field points they are
  at most 0.07 m (Texas) and 0.11 m (Michigan) off, but Texas was only checked
  near the two reefs. Vision Scout's results below use the same cameras, so
  camera errors do not show in them. A tool with its own camera can lose a
  little within 0.5 m for that reason alone.
- **Phase times** were read from the score bar, to about 0.3 seconds. One
  Michigan moment (frame 1720) falls between autonomous and teleop, so your
  scorer leaves out its six robots.
- **Another download can have another fingerprint.** Check the frame count and
  alignment, then add it to `aligned_encodes`.

**Do not use the full 10 Hz grid with these marks.**
`video_benchmark --crabbots` turns the 201 Texas marks into 348 samples and the
218 Michigan marks into 180, because random moments do not fall on its grid.
`check.py` uses `synoptic.evaluate`, which counts each mark once.

## Vision Scout on these matches

[Vision Scout](https://github.com/jonathannorris/frc-vision-scout) at `1825f53`,
each version run once with settings frozen before the matches were drawn. The
second version uses Crabbots' vH2 and vA0 detectors, joined, in place of its own.
**Both needed a person's kind of help with the screen layout and the camera**,
described in [broadcast-setup.md](broadcast-setup.md).

| Match | Detectors | Right ≤1 m | Wrong ≤1 m | Unnamed | Missed | Right ≤0.5 m |
|---|---|---:|---:|---:|---:|---:|
| Texas (201) | Vision Scout | 144 (71.6%) | 1 | 36 | 20 | 140 (69.7%) |
| Texas (201) | Crabbots | **185 (92.0%)** | 0 | 15 | 1 | **183 (91.0%)** |
| Michigan (218) | Vision Scout | 213 (97.7%) | 0 | 5 | 0 | 204 (93.6%) |
| Michigan (218) | Crabbots | **216 (99.1%)** | 0 | 2 | 0 | 204 (93.6%) |

- Unnamed means that the tool was not sure and gave no name. With its best
  guesses, Texas goes to 177 right and 4 wrong with its own detectors, and 199
  right and 1 wrong with Crabbots'. Michigan is 218 of 218 with both.
- Estimated positions are included.
- These scores were also computed with a separate scorer. Both gave the same
  counts for every version.
- With whole tracks, a count can change by 1 at 1 m. `synoptic.evaluate` takes
  the track frame nearest the middle of each 0.1 s, not the marked frame.
  `tracks/` holds only the marked frames.

## License

The files in this folder and the two match files are offered under AGPL-3.0.
They hold times, positions and team numbers, and no pictures or video.
Match lists, teams and video links come from [The Blue Alliance](https://www.thebluealliance.com).
Synoptic has no license file yet.
