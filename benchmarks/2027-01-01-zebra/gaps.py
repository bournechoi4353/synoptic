"""Cut gaps out of the trusted tracks and fill them: straight line against Synoptic's curve.

  python benchmarks/2027-01-01-zebra/gaps.py FOLDER            compare with gaps.csv
  python benchmarks/2027-01-01-zebra/gaps.py FOLDER --write    write it

FOLDER holds the tracks of fetch.py. Needs NumPy and SciPy. The curve is the one
of `--fill-gaps`, here drawn through the whole gap.
"""
import argparse
import csv
import sys
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter1d

from zebra import HERE, LENGTH, RATE, load, measured, width

sys.path.insert(0, str(HERE.parents[1]))
from synoptic.gap_fill import path, velocity

GAPS_S = 1, 2, 3, 5, 8, 12
SEEN = 15               # readings before and after a gap, 1.5 s
NOISE_M = .1            # slow noise on what the filler sees, like that of a camera
SMOOTH = 3
PER_ROBOT = 2
NEAR_S = 0, .5, 1, 1.5, 2, 2.5, 3, 4, 6
YEARS = {"2019 to 2022": ("2019", "2020", "2022"), "2023 and 2024": ("2023", "2024")}


def sightings(track, first):
    return [SimpleNamespace(frame=first + i, t=(first + i) / RATE, x_m=x, y_m=y, cameras=("main",))
            for i, (x, y) in enumerate(track)]


def fill(before, after, field):
    """Line and curve between the last sighting before a gap and the first one after it."""
    a, b = before[-1], after[0]
    frames = np.arange(a.frame + 1, b.frame)
    start, end = np.array([a.x_m, a.y_m]), np.array([b.x_m, b.y_m])
    line = start + (end - start) * ((frames - a.frame) / (b.frame - a.frame))[:, None]
    joined = path(a, b, velocity(before, len(before) - 1, -1, RATE), velocity(after, 0, 1, RATE), RATE, field)
    return line, line if joined is None else np.array([joined[0](f) for f in frames])


def cut(job):
    folder, key, start, seed = job
    random = np.random.default_rng(seed)
    _, xy, _ = load(folder, key)
    xy, found = measured(xy), []
    first, last = int(start * RATE), min(xy.shape[1], int(start * RATE) + 150 * RATE)
    spread = 1 / np.sqrt(np.sum(gaussian_filter1d(np.eye(1, 41, 20)[0], SMOOTH)**2))
    for robot in xy:
        for gap in GAPS_S:
            n = gap * RATE
            for _ in range(PER_ROBOT):
                at = random.integers(first + SEEN, last - n - SEEN)
                true = robot[at - SEEN:at + n + SEEN + 1]
                if not np.isfinite(true).all():
                    continue
                noise = gaussian_filter1d(random.normal(size=(len(true) + 40, 2)), SMOOTH, axis=0)[20:-20]
                seen = true + noise * NOISE_M * spread
                ways = fill(sightings(seen[:SEEN + 1], 0), sightings(seen[SEEN + n:], SEEN + n), (LENGTH, width(key)))
                found.append((gap, *(np.hypot(*(w - true[SEEN + 1:SEEN + n]).T) for w in ways)))
    return found


def table(folder):
    with (HERE / "matches.csv").open(newline="") as stream:
        trusted = [r for r in csv.DictReader(stream) if r["trusted"] == "yes"]
    yield "years", "gap_s", "from_sighting_s", "gaps", "line_mean_m", "line_over_1m_%", "curve_mean_m", "curve_over_1m_%"
    numbers = lambda e: (f"{e.mean():.2f}", f"{100 * (e > 1).mean():.0f}")
    for years, group in YEARS.items():
        jobs = [(folder, r["match"], max(0., float(r["moves_from_s"])), i) for i, r in enumerate(trusted) if r["match"][:4] in group]
        with Pool(8) as pool:
            found = [g for match in pool.imap(cut, jobs, chunksize=8) for g in match]
        for gap in GAPS_S:
            line, curve = (np.array([g[k] for g in found if g[0] == gap]) for k in (1, 2))
            yield years, str(gap), "all", str(len(line)), *numbers(line), *numbers(curve)
            inside = np.arange(1, gap * RATE) / RATE
            nearest = np.minimum(inside, gap - inside)
            for low, high in zip(NEAR_S, NEAR_S[1:]):
                part = (nearest > low + 1e-9) & (nearest <= high + 1e-9)
                if part.any():
                    yield years, str(gap), f"{low} to {high}", str(len(line)), *numbers(line[:, part]), *numbers(curve[:, part])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    found = [list(r) for r in table(args.folder)]
    for row in found:
        print(*row, sep="  ")
    if args.write:
        with (HERE / "gaps.csv").open("w", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(found)
        return 0
    with (HERE / "gaps.csv").open(newline="") as stream:
        same = list(csv.reader(stream)) == found
    print("Same as gaps.csv" if same else "DIFFERENT from gaps.csv")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
