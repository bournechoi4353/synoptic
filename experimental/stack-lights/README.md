# Team lights at the driver stations (experimental)

**Experimental. Nothing in Synoptic calls this.** Every driver station has a light that
says whether the robot of that team is linked, lost its link or was stopped.
`lights.py` reads these lights from the main camera of a broadcast, so that a robot that
stands still can be told apart from one that is being blocked or waits.

**It was tested only at events it was built on, and the lights behind a score bar are
listed by hand.** The code and the marks were made by AI agents. No person has checked
the marks.

```sh
python experimental/stack-lights/lights.py VIDEO SETUP.json OUT.json
python experimental/stack-lights/check.py
python -m unittest discover -s experimental/stack-lights
```

| File | What it is |
|---|---|
| `lights.py` | The reader. It needs NumPy and OpenCV, no graphics card and no model |
| `lights_2026.json` | Where the lights hang. The only part that knows the season |
| `matches/` | 25 matches: camera, start, hidden and shifted lights, marks. Six have no video key, only the length of the video |
| `read/` | What the reader said for them, in half seconds |
| `check.py`, `results.csv` | Marks against reader, without video |

## What the lights mean

| Light | Meaning | The reader writes |
|---|---|---|
| Alliance colour, solid | enabled and linked | `#` |
| Alliance colour, a second on and a second off | link lost | `B` |
| Amber, solid | E-stop | `E` |
| Alliance colour solid, amber blinking fast, in auto | A-stop | `#`, and a time in `a_stop` |
| All off | bypassed, or no robot there | `.` |

This follows section 5.9.1 of the 2026 game manual, with one difference: in all 5 E-stops
that we saw, the alliance lamps were off. The manual says that they blink. In 7 of 7 cases
where a robot never appeared, its light was off for the whole match.

## Can they be seen?

In 19 matches from 19 events, 90 of 114 lights could be read, by eye or by the reader. In
13 of the 19 matches it was at least 5 of 6. The reader alone had 89.

- **A camera close to the field is the main problem,** because then some stations are
  outside the picture. Resolution is not: two videos with 720 lines were enough.
- **Score bars and heads** hide others. At 2026qcmo_qm5 no light can be read.
- **The side views did not help.** They showed one light that the main picture lacks, and
  that one is half behind the hub.

## Is the reader right?

One mark is one light at one moment, compared with the next 2.5 seconds of the reader:

| Marks | Right |
|---|---:|
| **Six other matches, marked before the reader ran on them** | **272 of 272** |
| The 19 matches it was built on, marks as made | 478 of 508 |
| The same after 23 marks were corrected | 500 of 508 |

- **The 272 are 240 solid, 28 blinking and 4 E-stop.** Blinking comes from 7 robots and
  E-stop from one. "Always solid" would be right at 88 % of them.
- **They come from six events the reader had been built on,** with the camera of the other
  match at that event. At an event it has never seen it can be worse.
- **The corrections favour the reader.** The first pictures for marking were too small, and
  only marks that the reader disagreed with were looked at again.
- **A-stops are weaker.** Of 13 that it named 12 were real, and it missed all 3 in
  2026vache_qm28, where the amber lamp is pale.

## What it is good for

In the 16 matches of [2026-12-31](../../benchmarks/2026-12-31/README.md), compared with the
paths of Crabbots after auto:

| Light | Robot time | Moving faster than 0.3 m/s |
|---|---:|---:|
| Solid | 8260 s | 61% |
| Blinking | 468 s | 8% |
| E-stop | 172 s | 1% |

- **Of 11 robots that stood still for 30 s or more** with a readable light, 9 had lost their
  link or were stopped. Two had a solid light.
- **Nearly all the movement while blinking** is one robot, whose link dropped about 8 times
  for 4 to 10 seconds.
- **A solid light does not say why a robot stands.** It can be broken, blocked or waiting.

## How it works

1. The places in `lights_2026.json` and the camera say where each light is. A small
   picture is cut out round it in every frame.
2. All lights go on together at the start and off together 164.5 seconds later. What
   changes there is the lamp, and its dark and lit level are known.
3. At least four turns of 0.6 to 1.5 seconds in a row are blinking. Amber is read from the
   colour of the lamp below.

It took 15 to 30 seconds per match on 4 processor threads.

## What is missing

- **Hidden lights come from a list made by hand** (`hidden`). Without it the reader takes a
  score bar for a solid light. The screen layout should say this.
- **In 6 of the 25 matches lights were shifted by hand** (`moved`), by up to half a metre,
  mostly near the edge of the picture. Two of them are among the six other matches.
- **The camera must be right** for the whole match.
- **A test at events the reader has never seen,** with more E-stops.
- **Other seasons** need their own file of places. Only 2026 was tried.
- **Lights are named by station,** like `red1`. Which team stands there comes from the
  match schedule.

## Sources and license

- The cameras in `matches/` come from
  [Crabbots Scout](https://github.com/team12126/crabbotsStrategyModel) by FRC 12126, version
  `903736e`, AGPL-3.0. No code of Crabbots, Parallax or Vision Scout is in this folder.
- The meaning of the lights and the places of the stations come from the 2026 game manual,
  the match videos from [The Blue Alliance](https://www.thebluealliance.com). No pictures
  or video are here.
- Our files are offered under AGPL-3.0. Synoptic has no license file yet.
