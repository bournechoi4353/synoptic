"""Offline benchmark. Repeat --case COMPARISON TRUTH [TRUTH ...] per match.

Rates use visible team samples, not predictions. Coverage includes unnamed
positions within 1 m. A swap is a consecutive run of 100 ms samples assigned
the same wrong team within 1 m, not necessarily a reciprocal exchange.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

from . import adapters, evaluate, hybrid
from .__main__ import load
from .contract import number, point, require, validate, verify_video


def restore(match, row):
    require(row["source"] in ("observed", "interpolated", "coasting", "held", "unknown"),
            "invalid point provenance")
    p = point(match, row["frame"], row["track"], row["team"], row["alliance"],
              row["x_m"], row["y_m"], row["source"], row["cameras"],
              row["detector_confidence"], row["identity_confidence"], row["source_t"],
              row["tracker_confidence"])
    require(p is not None and p.t == row["t"], "point clock mismatch")
    return p


def swaps(reference, predictions):
    """Track each directed misassignment independently; never bridge missing bins."""
    streaks = {}
    episodes = []
    for tick, robots in sorted(reference.items()):
        candidates = predictions.get(tick, [])
        for j, i in evaluate.assign(robots, candidates, 1):
            actual, predicted = robots[j].team, candidates[i].team
            if predicted is None or predicted == actual:
                continue
            key = actual, predicted
            episode = streaks.get(key)
            if episode is None or episode["end_s_exclusive"] != tick / 10:
                episode = dict(team=actual, assigned_team=predicted, start_s=tick / 10, samples=0)
                episodes.append(episode)
                streaks[key] = episode
            episode["samples"] += 1
            episode["end_s_exclusive"] = (tick + 1) / 10
            episode["duration_s"] = episode["samples"] / 10
    return episodes


def score_case(paths):
    comparison, *labels = paths
    require(labels, "each --case needs comparison JSON and at least one truth file")
    data = json.loads(comparison.read_bytes())
    require(data["schema_version"] == 1 and "runs" in data, "expected full v1 comparison")
    match = data["match"]
    validate(match)
    require(data.get("crabbots_video"), "missing Crabbots video fingerprint")
    verify_video(match, {"fingerprint": data["crabbots_video"]})
    runs = {name: load(restore(match, row) for row in data["runs"][name])
            for name in ("crabbots", "parallax")}
    records = hybrid.combine_with_evidence(runs["crabbots"], runs["parallax"])
    runs["hybrid"] = [record.point for record in records]
    runs["selective"] = list(hybrid.selective(runs["crabbots"], runs["parallax"]))
    # A high-rate primary can otherwise hide almost all fused frames when
    # selecting the frame nearest each bin centre. Compare the same subset.
    common = {p.frame for p in runs["crabbots"]} & {p.frame for p in runs["parallax"]}
    for name in ("crabbots", "parallax", "hybrid", "selective"):
        runs[name+"_shared_frames"] = [p for p in runs[name] if p.frame in common]
    truth = load(p for path in labels for p in adapters.truth(match, path))
    scores = evaluate.compare(truth, runs)
    reference = evaluate.samples(truth, reference=True)
    for name, modes in scores.items():
        for mode, counts in modes.items():
            if counts is not None:
                selected = evaluate.samples(p for p in runs[name]
                                            if mode == "all" or p.source == "observed")
                episodes = swaps(reference, selected)
                counts["swaps"] = episodes
                counts["swap_count"] = len(episodes)
                counts["longest_swap_s"] = max((s["duration_s"] for s in episodes), default=0)
    roster = {team for side in ("red", "blue") for team in match["alliances"][side]
              if team is not None}
    teams = {p.team for p in truth}
    return dict(match_key=match["match_key"], event_key=match["event_key"],
                video=match["video"]["fingerprint"], truth_teams=sorted(teams),
                unlabeled_teams=sorted(roster - teams), truth_team_coverage=len(teams) / len(roster),
                shared_frames=len(common), associations=dict(Counter(r.decision for r in records)),
                substitutions=sum(p.track.startswith("secondary:") for p in runs["selective"]),
                scores=scores)


def pool(results):
    # Don't silently compare observed-only scores on different match subsets.
    if any(result is None for result in results):
        return None
    totals = {radius: {key: sum(result[radius][key] for result in results)
                       for key in results[0][radius]} for radius in ("1m", "0.5m")}
    totals["longest_swap_s"] = max(result["longest_swap_s"] for result in results)
    totals["swap_count"] = sum(result["swap_count"] for result in results)
    return totals


def summarize(scores, thresholds):
    for modes in scores.values():
        for result in modes.values():
            if result is None:
                continue
            wide, close = result["1m"], result["0.5m"]
            n = wide["samples"]
            result["coverage"] = (n - wide["missed"]) / n
            result["named_coverage"] = (wide["correct"] + wide["wrong"]) / n
            result["correct_1m"] = wide["correct"] / n
            result["correct_0.5m"] = close["correct"] / n
            result["wrong_rate"] = wide["wrong"] / n
            checks = {
                "correct_1m": result["correct_1m"] >= thresholds["min_correct_1m"],
                "correct_0.5m": result["correct_0.5m"] >= thresholds["min_correct_05m"],
                "wrong_rate": result["wrong_rate"] < thresholds["wrong_below"],
                "coverage": result["coverage"] >= thresholds["min_coverage"],
            }
            if thresholds["max_swap_s"] is not None:
                checks["longest_swap_s"] = result["longest_swap_s"] <= thresholds["max_swap_s"]
            result["checks"] = checks
            result["passed"] = all(checks.values())


def benchmark(cases, thresholds):
    matches = [score_case(paths) for paths in cases]
    require(len({m["match_key"] for m in matches}) == len(matches), "duplicate match")
    aggregate = {name: {mode: pool([m["scores"][name][mode] for m in matches])
                        for mode in modes}
                 for name, modes in matches[0]["scores"].items()}
    for match in matches:
        summarize(match["scores"], thresholds)
    summarize(aggregate, thresholds)
    return dict(schema_version=1, thresholds=thresholds, matches=matches, aggregate=aggregate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="also save report to a new JSON file")
    parser.add_argument("--min-correct-1m", type=float, default=.95)
    parser.add_argument("--min-correct-05m", type=float, default=.85)
    parser.add_argument("--wrong-below", type=float, default=.005)
    parser.add_argument("--min-coverage", type=float, default=0)
    parser.add_argument("--max-swap-s", type=float)
    parser.add_argument("--check", action="store_true",
                        help="exit 1 if pooled hybrid (all positions) misses a threshold")
    args = parser.parse_args()
    try:
        limits = dict(min_correct_1m=args.min_correct_1m, min_correct_05m=args.min_correct_05m,
                      wrong_below=args.wrong_below, min_coverage=args.min_coverage)
        require(all(0 <= v <= 1 for v in limits.values()), "rates must be in [0, 1]")
        require(args.max_swap_s is None or number(args.max_swap_s) >= 0, "invalid swap limit")
        report = benchmark(args.case, dict(limits, max_swap_s=args.max_swap_s))
        encoded = json.dumps(report, indent=2, allow_nan=False)
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(encoded)
        print(encoded)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        parser.error(str(exc))
    if args.check and not report["aggregate"]["hybrid"]["all"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
