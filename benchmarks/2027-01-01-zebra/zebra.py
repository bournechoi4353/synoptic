"""Read Zebra MotionWorks tracks as The Blue Alliance gives them, and put them on the field.

Zebra counts in feet from the far corner on red's side, seen from the scoring table.
Synoptic counts in metres from blue's wall and the scoring table's side.
"""
import csv
import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FOOT = .3048
LENGTH = 16.54
RATE = 10               # readings a second
JUMP_M = .7             # between two readings, 7 m/s
EVEN_M, MOVING_M = .0065, .03       # a filled stretch: perfectly even steps of a moving robot


def load(folder, key):
    """Times in s, positions (6 robots, n, 2) in metres in Zebra's own frame, and the teams.

    NaN means no reading. The robots are in the order red 1 to 3, blue 1 to 3.
    """
    with gzip.open(Path(folder) / f"{key}.json.gz") as stream:
        data = json.load(stream)
    t = np.array(data["times"], float)
    xy, teams = np.full((6, len(t), 2), np.nan), []
    for i, robot in enumerate(data["alliances"]["red"] + data["alliances"]["blue"]):
        teams.append(robot["team_key"].removeprefix("frc"))
        for axis, name in enumerate(("xs", "ys")):
            values = np.array([np.nan if v is None else v for v in robot[name] or []], float)[:len(t)]
            xy[i, :len(values), axis] = values * FOOT
    return t, xy, teams


def runs(mask):
    """First and one-past-last index of every stretch in which the mask is true."""
    edge = np.diff(np.r_[0, np.asarray(mask, int), 0])
    return list(zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)))


def steps(track):
    return np.hypot(*np.diff(track, axis=0).T)


def straight(track):
    """Stretches of a second or more that were filled with a straight line, not measured."""
    even = np.abs(np.diff(track, 2, axis=0)).max(1) < EVEN_M
    return [(a, b) for a, b in runs(even & (steps(track)[1:] > MOVING_M)) if b - a >= RATE]


def measured(xy):
    """A copy without the filled stretches and without the readings around a jump."""
    xy = xy.copy()
    for robot in xy:
        filled, jumps = straight(robot), np.flatnonzero(steps(robot) > JUMP_M)
        for a, b in filled:
            robot[a:b + 2] = np.nan
        for j in jumps:
            robot[max(0, j - 2):j + 4] = np.nan
    return xy


def width(key):
    """Zebra keeps 27 ft also for the 2023 field, which is 8.01 m wide: centre on centre."""
    return 8.107 if key.startswith("2023") else 8.21


def to_field(xy, key):
    """Zebra's frame to Synoptic's, both in metres, without any correction."""
    return np.array([LENGTH, width(key)]) - xy


def apply(matrix, points):
    matrix = np.asarray(matrix)
    return points @ matrix[:, :2].T + matrix[:, 2]


def event_correction(key):
    """The correction of events.csv: a 2 x 3 matrix from `to_field` positions to corrected ones."""
    with (HERE / "events.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["event"] == key.split("_")[0]:
                return np.array([[float(row[c]) for c in line] for line in (("xx", "xy", "x0"), ("yx", "yy", "y0"))])
    raise KeyError(key)
