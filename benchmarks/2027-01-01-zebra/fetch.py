"""Download Zebra MotionWorks tracks from The Blue Alliance with your own key.

  TBA_KEY=... python benchmarks/2027-01-01-zebra/fetch.py FOLDER
      all matches of matches.csv, about 120 MB
  TBA_KEY=... python benchmarks/2027-01-01-zebra/fetch.py FOLDER --marked
      only the five marked matches, enough for check.py
  TBA_KEY=... python benchmarks/2027-01-01-zebra/fetch.py FOLDER --event 2023nyli2

Make a key on your account page at https://www.thebluealliance.com/account. Matches that
are already in the folder are skipped, so a stopped download can go on.
"""
import argparse
import csv
import gzip
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
API = "https://www.thebluealliance.com/api/v3/match/{}/zebra_motionworks"
TRIES = 3


def fetch(key, folder, token):
    target = folder / f"{key}.json.gz"
    if target.exists():
        return "there"
    request = urllib.request.Request(API.format(key), headers={"X-TBA-Auth-Key": token, "User-Agent": "zebra-tracks"})
    for attempt in range(TRIES):
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                data = json.load(response)
            break
        except urllib.error.HTTPError as error:
            if error.code in (401, 404):
                return "key refused" if error.code == 401 else "not found"
        except (OSError, ValueError):
            pass
        time.sleep(1 + attempt)
    else:
        return "failed"
    if data is None:
        return "not found"
    part = target.with_suffix(".part")
    with gzip.open(part, "wt") as stream:
        json.dump(data, stream)
    part.replace(target)
    return "fetched"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--marked", action="store_true")
    parser.add_argument("--event", action="append", help="can be given more than once")
    args = parser.parse_args()
    token = os.environ.get("TBA_KEY")
    if not token:
        parser.error("set TBA_KEY to your own key")
    if args.marked:
        keys = [p.stem for p in sorted((HERE / "marks").glob("*.json"))]
    else:
        with (HERE / "matches.csv").open(newline="") as stream:
            keys = [r["match"] for r in csv.DictReader(stream)]
        if args.event:
            keys = [k for k in keys if k.split("_")[0] in args.event]
    args.folder.mkdir(parents=True, exist_ok=True)
    counts = {}
    with ThreadPoolExecutor(4) as pool:
        for answer in pool.map(lambda k: fetch(k, args.folder, token), keys):
            counts[answer] = counts.get(answer, 0) + 1
    print(counts)


if __name__ == "__main__":
    main()
