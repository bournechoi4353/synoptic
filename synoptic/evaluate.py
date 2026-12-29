"""One-to-one spatial matching without using predicted team labels."""

from collections import defaultdict
from functools import lru_cache
from math import hypot

from .contract import require


def samples(points, reference=False):
    # Nearest to each 100 ms bin center; keep predictions from a single frame.
    bins = defaultdict(dict)
    for p in points:
        tick = int(p.t * 10)
        key = p.team if reference else p.frame
        bucket = bins[tick]
        if reference:
            if key not in bucket or abs(p.t - (tick + .5) / 10) < abs(bucket[key].t - (tick + .5) / 10):
                bucket[key] = p
        else:
            bucket.setdefault(key, []).append(p)
    if reference:
        return {k: list(b.values()) for k, b in bins.items()}
    return {k: min(b.values(), key=lambda ps: abs(ps[0].t - (k + .5) / 10))
            for k, b in bins.items()}


def assign(robots, predictions, radius):
    # DP over the <=6 truth robots: maximize covered robots, then minimize distance.
    @lru_cache(None)
    def solve(i, used):
        if i == len(predictions):
            return 0, 0, ()
        best = solve(i + 1, used)
        p = predictions[i]
        for j, r in enumerate(robots):
            d = hypot(p.x_m - r.x_m, p.y_m - r.y_m)
            if used & (1 << j) or d > radius:
                continue
            misses, cost, pairs = solve(i + 1, used | (1 << j))
            best = min(best, (misses - 1, cost + d, ((j, i),) + pairs))
        return best
    return solve(0, 0)[2]


def score(reference, predictions, radius):
    result = dict(samples=0, correct=0, wrong=0, unnamed=0, missed=0)
    for tick, robots in reference.items():
        candidates = predictions.get(tick, [])
        pairs = assign(robots, candidates, radius)
        result["samples"] += len(robots)
        result["missed"] += len(robots) - len(pairs)
        for j, i in pairs:
            team = candidates[i].team
            label = "unnamed" if team is None else "correct" if team == robots[j].team else "wrong"
            result[label] += 1
    return result


def compare(truth, runs):
    reference = samples(truth, reference=True)
    require(reference, "no visible in-play ground truth")
    report = {}
    for name, points in runs.items():
        report[name] = {}
        for mode in ("all", "observed"):
            if mode == "observed" and points and all(p.source == "unknown" for p in points):
                report[name][mode] = None
                continue
            selected = samples(p for p in points if mode == "all" or p.source == "observed")
            report[name][mode] = {f"{r}m": score(reference, selected, r) for r in (0.5, 1)}
    return report
