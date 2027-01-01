# Four events with difficult cameras • January 1, 2027

One qualification match from each of four 2026 events whose broadcasts show the
field in an unusual way. Every visible robot is marked at 12 random moments, and
the camera is given for each part of the match in which it stands still.

**The marks and the reference cameras were made by AI agents. No person has
checked them.** Treat a surprising result as a reason to look at the picture first.

| Event | Match | What is difficult |
|---|---|---|
| Magnolia | 2026mslr_qm22 | the near corners are outside the main picture, two small side views show part of them |
| North Charleston | 2026sccha_qm18 | the whole field in a narrow strip, seen from far and low |
| Hueneme | 2026capoh_qm27 | the camera is turned once during the match |
| Pacific Northwest championship | 2026pncmp_qm97 | full screen until 0:15.5 of the video, about 9 seconds of the match, then the picture gets smaller |

## Check it

From the repository root, without video, GPU or network (needs NumPy):

```sh
python benchmarks/2027-01-01/check.py
python benchmarks/2027-01-01/check.py --tracks 2026capoh_qm27 PATH/tracks.csv
```

The first command scores the positions in `tracks/` with `synoptic.evaluate` and
the cameras in [cameras.json](cameras.json), and compares them with
[results.csv](results.csv) and [cameras.csv](cameras.csv). The second scores your
own `tracks.csv` of the same video.

## The robots

Marks in play time, a robot within 1 m:

| Match | Marks | Version | Right | Wrong | Unnamed | Missed | Right with best guesses |
|---|---:|---|---:|---:|---:|---:|---:|
| Magnolia | 41 | Vision Scout, Crabbots' camera | 35 | 0 | 6 | 0 | 41 |
| | | Crabbots | 39 | 0 | 0 | 2 | – |
| North Charleston | 61 | Vision Scout, Crabbots' camera | 36 | 0 | 18 | 7 | 54 |
| | | Crabbots | 44 | 0 | 11 | 6 | – |
| Hueneme | 48 | Vision Scout, one camera per stretch | 34 | 1 | 9 | 4 | 43 |
| | | Crabbots | 31 | 1 | 1 | 15 | – |
| | | Crabbots, one camera per stretch | 42 | 0 | 2 | 4 | – |
| Pacific Northwest | 51 | Vision Scout, Crabbots' camera | 43 | 0 | 5 | 3 | 48 |
| | | Crabbots | 48 | 0 | 0 | 3 | – |

- **With a right camera the robots in the picture are followed** at 89 to 100 %
  of the marks. In the [16 region matches](../2026-12-31/README.md) it was 82 to 100 %.
- **Hueneme, as the tools come:** Vision Scout refused the match, because its own
  check saw robots standing in the walls. Crabbots did not notice the turn and
  puts robots about 1 m off after it.
- **Hueneme, one camera per stretch:** for Crabbots only its finished places were
  moved to the second camera. Paths and names are the same. For Vision Scout two
  runs were joined by hand in the middle of the turn, and its refusal was overruled
  for the first one.
- **North Charleston is the weakest.** Robots stand behind referees, the near
  railing or the hub, and one or two pixels are already 0.3 m there.
- **Pacific Northwest:** the three misses of Vision Scout are one robot at the far
  wall beside the score bar. Those of Crabbots are one second after the picture
  changed.

## The cameras

Middle distance on the floor to the reference camera:

| Match | Part of the video | Crabbots' camera | Set up again for this part | `--check-camera` says |
|---|---|---:|---:|---|
| Magnolia | all | 0.09 m | | confirmed |
| North Charleston | all | 0.07 m | | look at it, a false alarm |
| Hueneme | until 1:55 | 0.05 m | 0.05 m | look at it, from 1:57 |
| Hueneme | from 2:02 | **1.12 m** | 0.06 m | the same alarm, right |
| Pacific Northwest | until 0:15.5 | **3.30 m** | 0.03 m | confirmed, **missed** |
| Pacific Northwest | from 0:16 | 0.02 m | 0.02 m | confirmed |

- **Crabbots' camera was right wherever the picture stayed the same.**
- **A camera for each part repairs both others.**
  [experimental/camera-stretches](../../experimental/camera-stretches/README.md)
  found these parts and set up the cameras.
- **The false alarm** comes from the second camera, which took a side view for the
  main picture.
- **The miss:** the check looks every 5 seconds and wants three bad moments in a
  row. Only two fell into the full-screen part.

## How the marks were made

- **Choice** — the events by hand, the match of each event by lot.
- **Order** — marks and moments were locked with checksums before any tool looked
  for robots in the video.
- **What is marked** — the middle of the robot's bumper ring, in pixels of the
  1920 × 1080 picture (`uv`). The video of North Charleston is 1280 × 720, its
  marks are scaled.
- **What counts** — `visible`, also with `partly_hidden`. These are 207 marks, and
  201 of them fall in play time. The 4 `side_view` marks are seen only in a side
  view of Magnolia. `estimated` and `unknown` do not count.
- **Meters** — `field_xy` is the mark put on the floor with the reference camera
  of its part, at a height of 0.12 m. During the turn at Hueneme
  (`camera_moving`) the picture was first laid on that of the nearest still part.

[cameras.json](cameras.json) holds the reference cameras, Crabbots' own camera and
those per stretch, in the form of `synoptic.camera_check.View` and in pixels of the
1920 × 1080 picture. `box` is the part of the picture that the camera covers.

## Limits

- **One match per event** says little about an event. Other matches at North
  Charleston have other screens, and the camera at Hueneme may move more often.
- **About 50 marks per match:** one robot more or less is 2 %.
- **Only visible robots are marked.** At Hueneme a third of all robot places cannot
  be known from the main picture, however good a tracker is.
- **No marked moment falls into the full-screen seconds.** The table of the
  robots says nothing about them.
- **At North Charleston the numbers are mostly a smear.** Some names come from
  following a robot over several pictures.
- **The stretches were searched after the changes had been seen.** The limits are
  those of the camera check and were not adjusted.
- **After tuning on them,** count these as development matches.

## Versions, sources and license

- [Vision Scout](https://github.com/jonathannorris/frc-vision-scout) `f8e478d`
  (MIT license) with the camera of Crabbots, as in
  [experimental/vision-scout-camera](../../experimental/vision-scout-camera/README.md).
- Crabbots Scout by FRC 12126 at `903736e` with its public models at `340fade`,
  default settings. Parallax by FRC 2102 at `522163cb` in the camera check. Both
  are AGPL-3.0, and no code of theirs is in this folder.
- Match lists, teams and video links come from
  [The Blue Alliance](https://www.thebluealliance.com). The files here hold times,
  positions, cameras and team numbers, and no pictures or video.
- They are offered under AGPL-3.0. Synoptic has no license file yet.
