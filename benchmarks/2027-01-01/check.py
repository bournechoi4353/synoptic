"""Score tracks at the marked moments with Synoptic's own evaluator, and compare the cameras.

  python benchmarks/2027-01-01/check.py
      scores the positions in tracks/ and the cameras in cameras.json,
      and compares both with results.csv and cameras.csv
  python benchmarks/2027-01-01/check.py --tracks 2026capoh_qm27 PATH/tracks.csv
      scores another run on the same video (a full Crabbots-style tracks.csv)

This file contains no scoring of its own: it calls synoptic.adapters, synoptic.evaluate
and, for the cameras, the lens model of synoptic.camera_check. It needs NumPy.
"""
import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COUNTS = ("samples", "correct", "wrong", "unnamed", "missed")
LENGTH, WIDTH = 16.541, 8.069


def score(key, tracks):
    from synoptic.__main__ import load
    from synoptic.adapters import crabbots, truth
    from synoptic.contract import validate
    from synoptic.evaluate import compare
    match = json.loads((HERE.parents[1] / "matches" / f"{key}.json").read_bytes())
    validate(match)
    labels = load(p for f in sorted((HERE / "truth" / key).glob("*.json")) for p in truth(match, f))
    return compare(labels, {"run": load(crabbots(match, tracks))})["run"]["all"]


def with_guesses(source, folder):
    """The same positions, with the best guess as the name where the tool was not sure."""
    target = Path(folder) / source.name
    with source.open(newline="") as a, target.open("w", newline="") as b:
        rows = csv.DictReader(a)
        out = csv.DictWriter(b, rows.fieldnames)
        out.writeheader()
        for row in rows:
            out.writerow({**row, "team": row["best_guess"]})
    return target


def score_all():
    rows = [["match", "version", "names", "radius", *COUNTS]]
    with tempfile.TemporaryDirectory() as folder:
        for source in sorted((HERE / "tracks").glob("*.csv")):
            key, version = source.name.removesuffix(".csv").split(".")
            named = [("sure", source)]
            if version.startswith("vision-scout"):
                named.append(("best guess", with_guesses(source, folder)))
            for names, path in named:
                for radius, counts in score(key, path).items():
                    rows.append([key, version, names, radius, *(str(counts[c]) for c in COUNTS)])
    return rows


def compare_cameras():
    """Distance on the floor that the reference camera sees, to the camera under test."""
    from synoptic.camera_check import View
    x, y = np.meshgrid(np.arange(.125, LENGTH, .25), np.arange(.125, WIDTH, .25))
    floor = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    rows = [["match", "from_s", "to_s", "camera", "middle_m", "share_over_0.5m"]]
    for key, cameras in json.loads((HERE / "cameras.json").read_text()).items():
        for part, reference in enumerate(r for r in cameras["reference"] if r["view"] == "main"):
            span = reference.get("video_s", ["", ""])
            view = View(reference["camera"])
            pixels = view.project(floor)
            seen = np.all((pixels >= view.box[:2]) & (pixels <= view.box[2:]), axis=1)
            tested = [("crabbots", cameras["crabbots"])]
            if "crabbots_per_stretch" in cameras:
                tested.append(("crabbots-per-stretch", cameras["crabbots_per_stretch"][part]["camera"]))
            for name, camera in tested:
                off = np.hypot(*(View(camera).floor(pixels[seen]) - floor[seen, :2]).T)
                off[~np.isfinite(off)] = np.inf
                rows.append([key, *map(str, span), name, f"{np.median(off):.2f}", f"{np.mean(off > .5):.2f}"])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--synoptic", type=Path, default=HERE.parents[1], help="Synoptic checkout, if this folder is not inside one")
    parser.add_argument("--tracks", nargs=2, metavar=("MATCH", "CSV"))
    parser.add_argument("--write", action="store_true", help="write the two result files instead of comparing with them")
    args = parser.parse_args()
    sys.path.insert(0, str(args.synoptic))
    if args.tracks:
        print(json.dumps(score(args.tracks[0], Path(args.tracks[1])), indent=2))
        return 0
    same = True
    for name, rows in (("results.csv", score_all()), ("cameras.csv", compare_cameras())):
        for row in rows:
            print(*row, sep="  ")
        if args.write:
            with (HERE / name).open("w", newline="") as stream:
                csv.writer(stream, lineterminator="\n").writerows(rows)
            continue
        with (HERE / name).open(newline="") as stream:
            equal = list(csv.reader(stream)) == rows
        print(f"Same as {name}\n" if equal else f"DIFFERENT from {name}\n")
        same &= equal
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
