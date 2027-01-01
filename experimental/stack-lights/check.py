"""Compare what the reader said with the marks made by eye.

  python experimental/stack-lights/check.py            compare with results.csv
  python experimental/stack-lights/check.py --write    write it

It needs no video: read/ holds the output of lights.py for every match.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEN = dict(S="solid", a="solid", B="blinking", E="e-stop", O="off")       # a: solid with amber blinking
READ = {"#": "solid", "B": "blinking", "E": "e-stop", ".": "off", "?": "not readable"}
LOOKED = 5              # half seconds from a marked moment on, as long as the eye looked


def answers(match, which):
    """Every mark with what the reader says at that moment."""
    said = json.loads((HERE / "read" / f"{match['match_key']}.json").read_text())
    for name, marks in match["marks"]["lights"].items():
        for t, letter in zip(match["marks"]["video_s"], marks.get(which, marks["seen"])):
            if letter == "?":
                continue
            first = max(0, int((t - said["start"]) / .5))
            letters = said["lights"][name]["state"][first:first + LOOKED] if name in said["lights"] else ""
            yield SEEN[letter], READ[Counter(letters or "?").most_common(1)[0][0]]


def rows():
    matches = [json.loads(p.read_text()) for p in sorted((HERE / "matches").glob("*.json"))]
    yield ["set", "marks", "seen", "read", "moments"]
    for group, which in (("blind", "seen"), ("first", "seen"), ("first", "corrected")):
        counts = Counter(a for m in matches if m["set"] == group for a in answers(m, which))
        for (seen, read), n in sorted(counts.items()):
            yield [group, "as made" if which == "seen" else "corrected", seen, read, str(n)]
        right = sum(n for (seen, read), n in counts.items() if seen == read)
        answered = sum(n for (_, read), n in counts.items() if read != "not readable")
        print(f"{group}, {which}: {right} of {answered} right")


def main():
    found = list(rows())
    if "--write" in sys.argv[1:]:
        with (HERE / "results.csv").open("w", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(found)
        return 0
    with (HERE / "results.csv").open(newline="") as stream:
        same = list(csv.reader(stream)) == found
    print("Same as results.csv" if same else "DIFFERENT from results.csv")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
