"""Compare the Zebra tracks with the marks, and the Crabbots tracker with the Zebra tracks.

  python benchmarks/2027-01-01-zebra/check.py FOLDER            compare with results.csv
  python benchmarks/2027-01-01-zebra/check.py FOLDER --write    write it

FOLDER holds the tracks of the five marked matches (fetch.py --marked). Needs NumPy.
Robots are paired with `synoptic.evaluate.assign`, and the estimates of `--fill-gaps` come
from `synoptic.gap_fill`.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from zebra import HERE, RATE, apply, event_correction, load, measured, to_field

sys.path.insert(0, str(HERE.parents[1]))
from synoptic.contract import point
from synoptic.evaluate import assign
from synoptic.gap_fill import refill

FAR_M = 1.


def read_at(t, track, when):
    return np.stack([np.interp(when, t, track[:, axis], left=np.nan, right=np.nan) for axis in (0, 1)], -1)


def fit(points, targets):
    """A 2 x 3 matrix by least squares in which marks far off count less."""
    design, weight = np.c_[points, np.ones(len(points))], np.ones(len(points))
    for _ in range(20):
        matrix = np.linalg.lstsq(design * weight[:, None], targets * weight[:, None], rcond=None)[0]
        weight = 1 / np.sqrt(1 + (np.hypot(*(design @ matrix - targets).T) / .3)**2)
    return matrix.T


def at_the_marks(folder, match):
    """Distance from each mark to its team's track, as it comes and with two corrections.

    Also whether that track is the nearest one of its alliance.
    """
    key = match["match_key"]
    t, xy, teams = load(folder, key)
    field = to_field(xy, key)
    seconds = np.array([m["video_s"] for m in match["marks"]])
    marked = np.array([m["field_xy"] for m in match["marks"]])
    when = seconds - match["zebra_zero_at_video_s"]
    tracks = np.array([read_at(t, robot, when) for robot in field])
    robots = np.array([teams.index(m["team"]) for m in match["marks"]])
    own = tracks[robots, np.arange(len(robots))]
    from_marks = np.empty_like(tracks)
    for second in set(seconds):         # a moment is never corrected with its own marks
        others = seconds != second
        from_marks[:, ~others] = apply(fit(own[others], marked[others]), tracks[:, ~others])
    for how, placed in (("as it comes", tracks), ("corrected per event", apply(event_correction(key), tracks)),
                        ("corrected with other marks", from_marks)):
        off = np.hypot(*np.moveaxis(placed - marked, -1, 0))
        off[np.arange(6)[:, None] // 3 != robots // 3] = np.inf
        mine = off[robots, np.arange(len(robots))]
        yield how, mine, mine <= np.nanmin(off, 0)


def contract(match):
    fps, c = match["video"]["fps"], match["clock"]
    return dict(alliances=match["alliances"], video=match["video"], clock=dict(
        start_frame=round(c["auto_start_s"] * fps), auto_end_frame=round((c["auto_start_s"] + c["auto_s"]) * fps),
        teleop_frame=round(c["teleop_start_s"] * fps), auto_s=c["auto_s"], teleop_s=c["teleop_s"]))


def tracker(match):
    """Crabbots' positions in play time, ten a second, as Synoptic's points."""
    points, rules = [], contract(match)
    with (HERE / "tracks" / f"{match['match_key']}.crabbots.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            points.append(point(rules, round(float(r["video_s"]) * match["video"]["fps"]), r["track"], r["team"],
                                r["alliance"], r["x_m"], r["y_m"], r["source"],
                                ("main",) if r["source"] == "observed" else (), identity=r["identity_confidence"]))
    return [p for p in points if p]


def against_the_tracks(folder, match, points, frames):
    """Share of robot time that is followed, named right and wrong, and how good filled positions are."""
    key, fps = match["match_key"], match["video"]["fps"]
    t, xy, teams = load(folder, key)
    when = np.array(frames) / fps - match["zebra_zero_at_video_s"]
    truth = [apply(match["track_to_field"], read_at(t, robot, when)) for robot in to_field(measured(xy), key)]
    here = defaultdict(list)
    for p in points:
        here[p.frame].append(p)
    count, filled = dict(robots=0, followed=0, right=0, wrong=0), []
    for i, frame in enumerate(frames):
        robots = [SimpleNamespace(team=int(team), x_m=track[i, 0], y_m=track[i, 1])
                  for team, track in zip(teams, truth) if np.isfinite(track[i]).all()]
        count["robots"] += len(robots)
        for r, p in assign(robots, here[frame], FAR_M):
            count["followed"] += 1
            name = here[frame][p].team
            count["right"] += name == robots[r].team
            count["wrong"] += name not in (None, robots[r].team)
        for p in here[frame]:
            filled += [np.hypot(p.x_m - r.x_m, p.y_m - r.y_m) for r in robots if p.source != "observed" and p.team == r.team]
    return count, filled


def marks_row(key, how, off, nearest):
    return ("marks", key, how, str(len(off)), f"{np.median(off):.2f}", f"{np.percentile(off, 90):.2f}", str(nearest.sum()))


def rows(folder):
    far = lambda e: (f"{np.mean(e):.2f}", f"{100 * np.mean(np.array(e) > FAR_M):.1f}") if len(e) else ("", "")
    matches = [json.loads(p.read_text()) for p in sorted((HERE / "marks").glob("*.json"))]
    yield "marks", "match", "track", "marks", "middle_m", "90_percent_within_m", "own_track_nearest"
    total = defaultdict(list)
    for match in matches:
        for how, off, nearest in at_the_marks(folder, match):
            total[how].append((off, nearest))
            yield marks_row(match["match_key"], how, off, nearest)
    for how, parts in total.items():
        yield marks_row("all", how, *map(np.concatenate, zip(*parts)))
    yield "tracker", "match", "gaps", "followed_%", "right_%", "wrong_%", "filled_s", "filled_mean_m", "filled_over_1m_%"
    shares, all_filled = defaultdict(list), defaultdict(list)
    for match in (m for m in matches if "clock" in m):
        points, fps = tracker(match), match["video"]["fps"]
        frames = sorted({p.frame for p in points})
        for how, positions in (("as tracked", points), ("--fill-gaps", refill(points, fps, match["field_m"])[0])):
            count, filled = against_the_tracks(folder, match, positions, frames)
            share = [100 * count[k] / count["robots"] for k in ("followed", "right", "wrong")]
            shares[how].append(share)
            all_filled[how] += filled
            yield "tracker", match["match_key"], how, *(f"{s:.1f}" for s in share), f"{len(filled) / RATE:.0f}", *far(filled)
    for how, share in shares.items():
        yield "tracker", "mean", how, *(f"{s:.1f}" for s in np.mean(share, 0)), f"{len(all_filled[how]) / RATE:.0f}", *far(all_filled[how])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    found = [list(r) for r in rows(args.folder)]
    for row in found:
        print(*row, sep="  ")
    if args.write:
        with (HERE / "results.csv").open("w", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(found)
        return 0
    with (HERE / "results.csv").open(newline="") as stream:
        same = list(csv.reader(stream)) == found
    print("Same as results.csv" if same else "DIFFERENT from results.csv")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
