"""Recompute the headline metrics from the public per-match tables, offline."""

from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean


def read(name):
    with Path(__file__).with_name(name + ".csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def groups(rows, field):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[field]].append(row)
    return grouped


def total(rows, field):
    return sum(int(row[field]) for row in rows)


def average(rows, field):
    return mean(float(row[field]) for row in rows)


def accuracy(rows):
    for name, run in groups(rows, "configuration").items():
        for r in run:
            if sum(int(r[k]) for k in ("correct", "wrong", "unnamed", "missed")) != int(r["samples"]):
                raise ValueError(f"Inconsistent outcomes in {name} for {r['match']}")
        n = total(run, "samples")
        correct = total(run, "correct")
        print(f"{name:28} {correct:7,} / {n:7,}  {correct/n:6.2%}   {total(run, 'wrong'):,} wrong")


def main():
    for dataset, rows in groups(read("simulations"), "dataset").items():
        print(f"\n{dataset} • correct team within 1 m")
        accuracy(rows)
    print("\nFixed Scout tracks • v6 reads")
    for model, rows in groups(read("fixed-tracks"), "model").items():
        print(model, total(rows, "correct"), "correct,", total(rows, "wrong"), "wrong")

    print("\nLabeled broadcasts • correct team within 1 m")
    accuracy(read("labeled-matches"))
    print("\nReal bumper crops • within one source frame")
    eligible = [r for r in read("reader-and-appearance") if r["frame_tolerance"] == "1"]
    for name, rows in groups(eligible, "reader").items():
        print(name, total(rows, "right"), "right,", total(rows, "wrong"), "wrong of",
              total(rows, "kept"), "accepted from", total(rows, "crops"))

    print("\nAdditional broadcasts • direct named coverage, mean seconds and peak sampled GiB")
    for name, rows in groups(read("three-pipelines"), "run").items():
        named = total(rows, "observed_named") / total(rows, "possible")
        peak = max(float(r["process_peak_MiB"]) for r in rows) / 1024
        print(f"{name:20} {named:.2%}  {average(rows, 'seconds'):6.1f} s  {peak:.2f} GiB")

    rows = read("crossings")
    print("\nCrossings • same-input comparison")
    for r in rows:
        if int(r["replayed_old_rules_named"]) + int(r["restored"]) - int(r["removed"]) != int(r["s4_named"]):
            raise ValueError(f"Inconsistent crossing counts for {r['match']}")
        print(r["match"], r["replayed_old_rules_named"], "→", r["s4_named"],
              "named,", r["renamed"], "renamed,", r["s4_workspace_named"], "in workspace")
    print(f"{total(rows, 'windows')} windows, {average(rows, 's4_extraction_s'):.1f} s mean extra S4 pass")
    print(f"{total(rows, 'can_omit'):,} / {total(rows, 'full_vectors'):,} vectors unused in replay")

    tests = read("injected-swaps")
    print("\nInjected swaps • fully restored sequences")
    for column in ("previous_restored", "s4_only_restored", "combined_restored"):
        fixed = sum(int(r[column]) == int(r["pair_frames"]) for r in tests)
        print(column, fixed, "of", len(tests))


if __name__ == "__main__":
    main()
