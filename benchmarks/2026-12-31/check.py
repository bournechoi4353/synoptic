"""Score tracks at the marked moments with Synoptic's own evaluator.

  python benchmarks/2026-12-31/check.py
      scores the four sets of positions in tracks/ and compares them with results.csv
  python benchmarks/2026-12-31/check.py --tracks 2026tuis5_qm11 PATH/tracks.csv
      scores another run on the same video (a full Crabbots-style tracks.csv)

This file contains no scoring of its own: it calls synoptic.adapters and synoptic.evaluate.
"""
import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MATCHES = sorted(p.name for p in (HERE / "truth").iterdir())
VERSIONS = ("vision-scout", "vision-scout-crabbots-camera", "vision-scout-crabbots-detectors", "crabbots")
COUNTS = ("samples", "correct", "wrong", "unnamed", "missed")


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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--synoptic", type=Path, default=HERE.parents[1], help="Synoptic checkout, if this folder is not inside one")
    parser.add_argument("--tracks", nargs=2, metavar=("MATCH", "CSV"))
    parser.add_argument("--write", action="store_true", help="write results.csv instead of comparing with it")
    args = parser.parse_args()
    sys.path.insert(0, str(args.synoptic))
    if args.tracks:
        print(json.dumps(score(args.tracks[0], Path(args.tracks[1])), indent=2))
        return 0
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        for key in MATCHES:
            for version in VERSIONS:
                source = HERE / "tracks" / f"{key}.{version}.csv"
                for names, path in (("sure", source), ("best guess", with_guesses(source, folder))):
                    for radius, counts in score(key, path).items():
                        rows.append([key, version, names, radius, *(str(counts[c]) for c in COUNTS)])
                        print(*rows[-1], sep="  ")
    header = ["match", "version", "names", "radius", *COUNTS]
    if args.write:
        with (HERE / "results.csv").open("w", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows([header, *rows])
        return 0
    with (HERE / "results.csv").open(newline="") as stream:
        same = list(csv.reader(stream)) == [header, *rows]
    print("Same as results.csv" if same else "DIFFERENT from results.csv")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
