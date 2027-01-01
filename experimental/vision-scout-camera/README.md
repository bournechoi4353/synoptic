# Vision Scout with the camera of Crabbots (experimental)

**Experimental. Nothing in Synoptic calls this.** Crabbots finds the camera of a
broadcast by itself. Vision Scout finds and names the robots in a few minutes, but
needed help with the camera on many screens. `put_camera.py` connects the two, so that
no camera and no screen layout has to be made by hand.

The code was made by AI agents.

## How to run it

It needs both tools, installed as their own guides say. The six teams come from the
match schedule.

1. **Camera** — run Crabbots' `calibrate` with a moment in the match, 60 seconds into
   the video in our runs, then `refine-calibration`.
2. **Prepare** — Vision Scout: `python -m frc_vision_scout.batch prepare EVENT --quals-only`.
3. **Connect** — with Vision Scout's Python and the same settings:
   `python experimental/vision-scout-camera/put_camera.py MATCH CAMERA.json`.
4. **Track and name** — Vision Scout:
   `python -m frc_vision_scout.batch run EVENT --quals-only --until track --identity`.
   We ran it once with `--until detect` before this, which needs less memory.

Our runs used `FRC_SEASON=2026 FRC_ONE_PASS=1 FRC_IDENTITY_ENDVIEW=1
FRC_IDENTITY_MARGIN=10 FRC_DETECT_LAYOUT_WEIGHTS=require` and the matcher `v2_a` of
Vision Scout's public models.

## What the script does

- **Layout** — Vision Scout's own answer stays when its window covers 85 % of the
  floor in the picture. Else the rows of the field come from the camera, and the score
  bar that is seen most often is taken.
- **Lens** — the same lens in Vision Scout's form. Where its formula bends back just
  outside the field corner, it is kept rising. Vision Scout refuses it otherwise.
- **No score bar** — exit code 3. Vision Scout then needs the start time from elsewhere.

## What came out

| Matches | Marks | Right | Wrong | Right with best guesses | Wrong with best guesses |
|---|---:|---:|---:|---:|---:|
| [16 from 16 regions](../../benchmarks/2026-12-31/README.md) | 886 | 789 (89.1%) | 1 | 860 (97.1%) | 13 |
| the same with cameras checked by hand | 886 | 794 (89.6%) | 2 | 870 (98.2%) | 8 |

- **Camera and layout took about half a minute per match,** and the whole way from
  video to names 2.5 to 6.8 minutes. The complete Crabbots tracker took 16 to 24.
- **Layout:** Vision Scout knew 8 of the 16 screens. The script worked out the other 8.
- **It loses most at Chesapeake** (2026vache_qm20), where 33 instead of 41 of 57 robots
  are within 0.5 m and named right.

## Limits

- **One run per match.** The rules for the layout were fixed before any score was known.
  The repair of the lens was added after one match had been refused.
- **The marks were made by AI agents,** and no person has checked them.
- **Written for the 2026 screens** and Vision Scout `f8e478d`. It uses functions inside
  Vision Scout that may change.
- **One camera per match.** When the picture changes during the match, this fails, see
  [four events with difficult cameras](../../benchmarks/2027-01-01/README.md).
- This is a readable rewrite of the script of our runs. On 18 of the 20 matches it was
  compared with what that script had left: same layouts, same cameras.

## Sources and license

- [Vision Scout](https://github.com/jonathannorris/frc-vision-scout) `f8e478d`, MIT
  license. The script calls its functions. Its rule for the rows of the field follows
  the one of its detector.
- [Crabbots Scout](https://github.com/team12126/crabbotsStrategyModel) by FRC 12126 at
  `903736e`, AGPL-3.0, with its public models at `340fade`. Only the camera file it
  writes is used, no code.
- Our files are offered under AGPL-3.0. Synoptic has no license file yet.
