# Defense from positions (experimental)

**Experimental. Nothing in Synoptic calls this.** It reads the positions of six
robots and says who defends whom, for how long and in which way.

The code was made by AI agents. Most of the labels it was checked with were also
made by AI agents, and no person has checked those.

| File | What it does |
|---|---|
| `core3.py` | The rules. They know no game. |
| `games/<year>.json` | Areas, ways in, solid objects and rules of one game |
| `ledger.py` | What a robot shot or passed before, during and after a visit to the other side (2026) |
| `pin3.py`, `feat.py` | Pins, and distance and speed of two robots |
| `grid.py` | Reads a match in Vision Scout's open data format |

```sh
python -m unittest discover -s experimental/defense
```

```python
import sys; sys.path.insert(0, "experimental/defense")
import core3, ledger
kinds = core3.analyse(match, core3.Game(2026), ledger.visits)
```

It needs NumPy. `match` holds 5 samples a second: `t`, `live` and `tele`
(n values), `x`, `y` and `use` (6 × n, metres, blue wall at x = 0, robots in the
order red 1 to 3, blue 1 to 3), `arrow` (2 × n, whose hub is on), `hub` and
`pas` (6 × n, shots and passes) and `L` (one row per launch). `grid.match` makes
it from Vision Scout's files. There is no reader for Synoptic's own tracks yet.

## What it can and cannot do

One person watched 24 stretches of 8 to 12 seconds that the rules had never seen:

| | Right when it says so | Finds |
|---|---|---|
| Defense of any kind | 9 of 13 | 9 of 9 |
| Stealing | 5 of 5 | 5 of 8 |

- **It calls defense too often.** Parallax's own rule agreed with the person just as often.
- **Few cases.** With 24 stretches, the true shares can be far from these.
- **Zone defense** (`deny`) was right in 10 of 16 calls, checked only against labels made by AI agents.
- **`clear` is a hint only.** It was wrong in all 4 calls of an earlier test.
- **2025** ran with only a new game file, on one match with defenders. Shots and passes are not in those tracks, so stealing is not looked for.
- **2024 is only a description.** Some places are estimates, `Game(2024).main` is empty and the rules find nothing to guard.
- **Do not rank teams by it.** How much a team defends repeats from match to match. How much fuel it takes away does not.

The labels and the answers are not in this folder.

## Sources and license

- Places on the 2026 field come from the field file of
  [Vision Scout](https://github.com/jonathannorris/frc-vision-scout) (MIT license), those
  of 2024 and 2025 from the game manuals and WPILib's AprilTag layouts.
- No code of Crabbots, Parallax or Vision Scout is in this folder.
- Our files are offered under AGPL-3.0. Synoptic has no license file yet.
