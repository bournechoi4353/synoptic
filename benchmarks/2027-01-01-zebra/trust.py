"""Which events and matches can be trusted, from the tracks alone.

  python benchmarks/2027-01-01-zebra/trust.py FOLDER            compare with events.csv and matches.csv
  python benchmarks/2027-01-01-zebra/trust.py FOLDER --write    write them

FOLDER holds the tracks of fetch.py. Needs NumPy and SciPy.

Every match is judged by its own numbers. Every event is compared with the cleanest event
of its year: a map of where robots drive is laid on the other by shifting, stretching and
tilting it. That gives one correction per event. It knows nothing of the game.
"""
import argparse
import csv
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize

from zebra import HERE, JUMP_M, LENGTH, RATE, load, runs, steps, straight, width

CLEANEST = {"2019": "2019cc", "2020": "2020ncpem", "2022": "2022nyli", "2023": "2023nyli2", "2024": "2024orwil"}
BROKEN = {"2024waahs"}          # all robots lie in an X
Y_FLIPPED = {"2022wasno"}
MIDDLE, FIELD_WIDTH = np.array([8.27, 4.1]), 8.21
CELL, MAP_START, MAP_SIZE = .1, -1., (186, 102)
RULES = {       # a match counts when all of these hold
    "readings": lambda m: m["readings_share"] >= .9,
    "length": lambda m: 145 <= m["length_s"] <= 200,
    "start": lambda m: m["moves_from_s"] <= 20,
    "jumps": lambda m: m["jumps"] <= 5,
    "outside": lambda m: m["outside_share"] <= .01,
    "overlap": lambda m: m["overlap_s"] <= 3,
    "filled": lambda m: m["filled_s"] <= 30 and m["filled_longest_s"] <= 5,
}


def first_movement(t, xy):
    """When two robots have gone half a metre within 1.5 s."""
    far = np.hypot(*np.moveaxis(xy[:, 15:] - xy[:, :-15], 2, 0)) > .5
    at = np.flatnonzero(far.sum(0) >= 2)
    return float(t[at[0]]) if len(at) else np.nan


def judge(job):
    folder, key = job
    t, xy, _ = load(folder, key)
    there = np.isfinite(xy[..., 0])
    off = (xy < 0).any(-1) | (xy > [LENGTH, FIELD_WIDTH]).any(-1)
    close = sum(np.nansum(np.hypot(*(xy[i] - xy[j]).T) < .5) for i in range(6) for j in range(i))
    filled = [b - a for robot in xy for a, b in straight(robot)]
    speed = np.hypot(*np.moveaxis(np.gradient(xy, axis=1), 2, 0)) * RATE
    return dict(
        match=key, length_s=t[-1], readings_share=there.mean(1).min(), moves_from_s=first_movement(t, xy),
        jumps=sum(int(np.nansum(steps(robot) > JUMP_M)) for robot in xy),
        outside_share=off[there].mean() if there.any() else np.nan, overlap_s=close / RATE,
        filled_s=sum(filled) / RATE, filled_longest_s=max(filled, default=0) / RATE), xy[speed > .3].astype("f4")


def density(points, blur):
    h = np.histogram2d(*points.T, MAP_SIZE, [[MAP_START, MAP_START + n * CELL] for n in MAP_SIZE])[0]
    return gaussian_filter(np.log1p(2 * h / h.mean()), blur)


GRID = np.stack(np.meshgrid(*((np.arange(n) + .5) * CELL + MAP_START for n in MAP_SIZE), indexing="ij"), -1) - MIDDLE


def warp(image, p):
    """The event's map as the reference event would show it, for shift p[:2] and matrix 1 + p[2:]."""
    at = GRID @ (np.eye(2) + np.reshape(p[2:], (2, 2))).T + p[:2] + MIDDLE
    return map_coordinates(image, np.moveaxis((at - MAP_START) / CELL - .5, -1, 0), order=1)


def likeness(a, b, part=slice(None)):
    return np.corrcoef(a[part].ravel(), b[part].ravel())[0, 1]


def lay_on(job):
    """Best correction of an event, how well the maps then agree, and the largest shift left in a tile."""
    event, points, reference = job
    if event in Y_FLIPPED:
        points = points * [1, -1] + [0, FIELD_WIDTH]
    starts = [np.r_[dx, np.zeros(5)] for dx in (-.5, 0, .5)]
    for blur in (4., 2.):
        mine, other = density(points, blur), density(reference, blur)
        best = min((minimize(lambda p: -likeness(other, warp(mine, p)), s, method="Powell",
                             bounds=[(-1.5, 1.5), (-1, 1)] + [(-.15, .15)] * 4,
                             options=dict(xtol=1e-4, ftol=1e-6)) for s in starts), key=lambda r: r.fun)
        starts = [best.x]
    shifts, left = np.arange(-.8, .81, .1), 0
    tiles = [(GRID[..., 0] > -8.27 + i * 4.13) & (GRID[..., 0] < -8.27 + (i + 1) * 4.13)
             & (GRID[..., 1] > -4.1 + j * 4.1) & (GRID[..., 1] < -4.1 + (j + 1) * 4.1) for i in range(4) for j in range(2)]
    moved = [(dx, dy, warp(mine, best.x + np.r_[dx, dy, np.zeros(4)])) for dx in shifts for dy in shifts]
    for tile in tiles:
        dx, dy = max(((likeness(other, m, tile), -abs(dx) - abs(dy), dx, dy) for dx, dy, m in moved))[2:]
        left = max(left, np.hypot(dx, dy))
    return event, best.x, -best.fun, left


def as_matrix(event, p):
    """The correction for positions in Synoptic's frame, as in zebra.apply."""
    matrix = np.eye(2) + np.reshape(p[2:], (2, 2))
    turn, size = np.linalg.inv(matrix), np.array([LENGTH, width(event)])
    flip = np.array([1, -1 if event in Y_FLIPPED else 1])
    start = np.array([0, FIELD_WIDTH if event in Y_FLIPPED else 0])
    # field -> Zebra's frame -> flipped if needed -> corrected -> field
    linear = turn * flip
    return np.c_[linear, size - (turn @ (size * flip + start - MIDDLE - p[:2]) + MIDDLE)]


def judge_events(points):
    jobs = [(e, v, points[CLEANEST[e[:4]]]) for e, v in points.items() if e not in (*CLEANEST.values(), *BROKEN)]
    found = {e: (np.zeros(6), 1., 0.) for e in points}
    with Pool(8) as pool:
        for event, p, fit, left in pool.imap_unordered(lay_on, jobs, chunksize=1):
            found[event] = p, fit, left
    for event, (p, fit, left) in sorted(found.items()):
        corners = np.array([(x, y) for x in (-1, 1) for y in (-1, 1)]) * MIDDLE
        worst = np.hypot(*(p[:2] + corners @ np.reshape(p[2:], (2, 2)).T).T).max()
        good = event not in BROKEN and fit >= .95 and left <= .35
        grade = "C" if not good else "A" if worst <= .5 and event not in Y_FLIPPED else "B"
        row = dict(event=event, grade=grade, worst_corner_m=f"{worst:.2f}", map_fit=f"{fit:.3f}", left_over_m=f"{left:.2f}")
        if event in BROKEN:
            row.update(worst_corner_m="", map_fit="", left_over_m="")
        matrix = as_matrix(event, p)
        row.update(zip(("xx", "xy", "x0", "yx", "yy", "y0"), (f"{v:.4f}" for v in matrix.ravel())))
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    keys = sorted(p.name.removesuffix(".json.gz") for p in args.folder.glob("*.json.gz"))
    matches, points = [], defaultdict(list)
    with Pool(8) as pool:
        for row, moving in pool.imap(judge, [(args.folder, k) for k in keys], chunksize=20):
            matches.append(row)
            points[row["match"].split("_")[0]].append(moving)
    missing = {CLEANEST[e[:4]] for e in points} - set(points)
    if missing:
        parser.error(f"the tracks of these events are needed to compare with: {sorted(missing)}")
    events = list(judge_events({e: np.concatenate(v) for e, v in points.items()}))
    grade = {e["event"]: e["grade"] for e in events}
    for row in matches:
        failed = [name for name, rule in RULES.items() if not rule(row)]
        row.update({k: f"{v:.3f}" if "share" in k else f"{v:.1f}" for k, v in row.items() if isinstance(v, float)})
        row.update(fails=" ".join(failed), trusted="no" if failed or grade[row["match"].split("_")[0]] == "C" else "yes")
    for event in events:
        mine = [m for m in matches if m["match"].startswith(event["event"] + "_")]
        event.update(matches=len(mine), trusted=sum(m["trusted"] == "yes" for m in mine))
    same = True
    for name, rows in (("events.csv", events), ("matches.csv", matches)):
        if args.write:
            with (HERE / name).open("w", newline="") as stream:
                out = csv.DictWriter(stream, rows[0], lineterminator="\n")
                out.writeheader()
                out.writerows(rows)
            continue
        with (HERE / name).open(newline="") as stream:
            old = {next(iter(r.values())): r for r in csv.DictReader(stream)}
        equal = all(old.get(next(iter(r.values()))) == {k: str(v) for k, v in r.items()} for r in rows)
        print(f"{len(rows)} rows, {'same as' if equal else 'DIFFERENT from'} {name}")
        same &= equal
    print("trusted matches:", sum(m["trusted"] == "yes" for m in matches), "of", len(matches))
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
