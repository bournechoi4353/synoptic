"""Check the historical benchmark inputs and summarize the recorded scores."""
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from synoptic import cascade, models
from synoptic.contract import require


def check(recordings=()):
    manifest = json.loads((HERE.parent / "models.json").read_bytes())
    require(manifest["crabbots"] == models.CRABBOTS_REV
            and manifest["parallax"] == models.PARALLAX_REV
            and manifest["models"] == models.main_pins(models.COMBINED)
            and manifest["fast"] and manifest["cascade"] == cascade.profile(True)
            and manifest["parallax_models"] == models.PARALLAX,
            "combined profile does not match the recorded manifest")
    with (HERE.parent / "labeled-matches.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["configuration"] == "2 s"]
    require(len(rows) == 3 and len({r["match"] for r in rows}) == 3, "missing or duplicate match")
    if recordings:
        files = {path.stem:path for path in recordings}
        require(len(recordings) == 3 and set(files) == {r["match"] for r in rows},
                "supply all three recordings named by match key")
        for key, path in files.items():
            require(models.sha256(path) == manifest["recordings_sha256"][key], f"wrong recording: {key}")
        print("All three recording hashes match.")
    totals = {key: sum(int(r[key]) for r in rows) for key in ("correct", "samples", "wrong")}
    print("Historical combined baseline (not fresh inference):", totals)
    print(f"Within 1 m: {100*totals['correct']/totals['samples']:.2f}%")
    return totals


if __name__ == "__main__":
    check(list(map(Path, sys.argv[1:])))
