"""Offline occlusion experiments. No annotations enter the fusion policies."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import json
from math import hypot
from pathlib import Path

from . import adapters, evaluate
from .__main__ import load
from .benchmark import restore, swaps
from .contract import require, validate, verify_video
from .models import sha256


@dataclass(frozen=True)
class Policy:
    cap: int | None = None  # ticks since last direct primary sighting
    radius: float = 0
    camera: str = "any"
    missing: bool = False
    streak: int = 1
    bridge: int = 0
    weight: float = 1
    smooth: int = 0
    nearest: bool = False
    crowd: float = 0


def policies():
    yield "primary", Policy()
    for cap in (0, 3, 10, 20, 40):
        yield f"cap_{cap}", Policy(cap)
    for radius in (.4, .8, 1.5, 3):
        yield f"replace_{radius}", Policy(radius=radius)
    for camera in ("corner", "multi"):
        yield camera, Policy(radius=1.5, camera=camera)
    for cap in (0, 10, 20, None):
        yield f"recover_{cap}", Policy(cap, 1.5, missing=True, streak=3)
    for bridge in (5, 15, 30):
        yield f"bridge_{bridge}", Policy(0, 1.5, missing=True, streak=3, bridge=bridge)
    for radius in (.8, 1.5):
        for weight in (.25, .5, .75):
            yield f"blend_{radius}_{weight}", Policy(radius=radius, weight=weight, missing=True)
    for window in (3, 6, 12):
        yield f"smooth_{window}", Policy(radius=1.5, weight=.5, smooth=window, missing=True)
    for cap in (10, 20, 30):
        yield f"nearest_{cap}", Policy(cap, 1.5, missing=True, weight=.5, nearest=True)
    for radius in (.7, 1, 1.4):
        yield f"crowd_{radius}", Policy(radius=1.5, weight=.5, missing=True, crowd=radius)
    for crowd in (.4, .6, .8):
        for window in (3, 12):
            yield f"guard_{crowd}_{window}", Policy(radius=1.5, weight=.5, smooth=window,
                                                   missing=True, crowd=crowd)
    for camera in ("any", "corner"):
        for radius in (1, 2, 3):
            yield f"guard_{camera}_{radius}", Policy(radius=radius, weight=.5, smooth=6,
                                                    camera=camera, missing=True, crowd=.6)


def distance(a, b):
    return hypot(a.x_m-b.x_m, a.y_m-b.y_m)


def eligible(point, policy):
    if point.source != "observed" or point.team is None:
        return False
    if policy.camera == "multi":
        return len(set(point.cameras)) >= 2
    if policy.camera == "corner":
        return any(c.startswith("corner") for c in point.cameras)
    return True


def donors(secondary, policy, boundary):
    tracks = defaultdict(dict)
    for tick, points in secondary.items():
        counts = Counter(p.team for p in points)
        for p in points:
            if counts[p.team] == 1 and eligible(p, policy):
                tracks[p.team][tick] = p
    accepted = defaultdict(dict)
    for team, track in tracks.items():
        run = []
        for tick in sorted(track):
            if run and (tick == boundary or tick != run[-1]+1
                        or distance(track[tick], track[run[-1]]) > .9):
                run = []
            run.append(tick)
            if len(run) == policy.streak:
                for t in run:
                    accepted[t][team] = track[t]
            elif len(run) > policy.streak:
                accepted[tick][team] = track[tick]
    return accepted


def bridge_gaps(bins, boundary, limit, stats):
    """Interpolate only between two measured fixes with feasible displacement."""
    last = {}
    for tick in sorted(bins):
        for p in bins[tick]:
            if p.team is None or p.source != "observed":
                continue
            start, a = last.get(p.team, (tick, p))
            last[p.team] = tick, p
            gap = tick-start
            if (not 1 < gap <= limit+1 or start < boundary <= tick
                    or distance(a, p) > .6*gap or a.alliance != p.alliance):
                continue
            fill = {}
            for t in range(start+1, tick):
                f = (t-start)/gap
                q = replace(a, t=(t+.5)/10, frame=round(a.frame+f*(p.frame-a.frame)),
                            x_m=a.x_m+f*(p.x_m-a.x_m), y_m=a.y_m+f*(p.y_m-a.y_m),
                            source="interpolated", cameras=(), identity_confidence=None,
                            detector_confidence=None, tracker_confidence=None, source_t=None)
                if any(r.team == p.team or distance(q, r) < .7 for r in bins.get(t, [])):
                    break
                fill[t] = q
            else:
                for t, q in fill.items():
                    bins.setdefault(t, []).append(q)
                stats["bridged"] += len(fill)


def next_seen(primary, boundary):
    future = {}
    for tick in sorted(primary, reverse=True):
        for p in primary[tick]:
            key = (p.team, p.track, tick >= boundary)
            if p.source == "observed":
                future[key] = tick
            elif p.team is not None and key in future:
                yield (tick, p.team, p.track), future[key]-tick


def correct(result, offsets, boundary, policy, stats):
    """Taper residual corrections within a continuous primary estimate segment."""
    for tick, points in result.items():
        for i, p in enumerate(points):
            if p.team is None or p.source not in ("interpolated", "held", "coasting"):
                continue
            corrections = []
            for step in (-1, 1):
                for n in range(0 if step < 0 else 1, policy.smooth+1):
                    t = tick+step*n
                    if (t < boundary) != (tick < boundary) or not any(
                            q.track == p.track and q.team == p.team and q.source == p.source
                            for q in result.get(t, [])):
                        break
                    if (t, p.team) in offsets:
                        corrections.append((1-n/(policy.smooth+1), *offsets[t, p.team]))
            if corrections:
                scale = policy.weight/max(1, sum(w for w, _, _ in corrections))
                x = p.x_m+scale*sum(w*dx for w, dx, _ in corrections)
                y = p.y_m+scale*sum(w*dy for w, _, dy in corrections)
                shifted = replace(p, x_m=x, y_m=y)
                if all(r is p or distance(shifted, r) >= .7 for r in points):
                    points[i] = shifted
                    stats["corrected"] += 1


def fuse(primary, secondary, boundary, policy):
    """Operate on 10 Hz bins, retaining each measurement's actual source frame."""
    fixes = donors(secondary, policy, boundary) if policy.radius else {}
    last = {}
    future = dict(next_seen(primary, boundary)) if policy.nearest else {}
    offsets = {}
    result = {}
    stats = Counter()
    for tick in sorted(primary.keys() | fixes.keys()):
        points = primary.get(tick, [])
        claims = Counter(p.team for p in points)
        out = []
        result[tick] = out
        for p in points:
            if p.source == "observed":
                out.append(p)
                if p.team is not None and claims[p.team] == 1:
                    last[p.team] = tick, p
                continue
            q = fixes.get(tick, {}).get(p.team)
            if (q and claims[p.team] == 1 and p.alliance == q.alliance
                    and distance(p, q) <= policy.radius and abs(p.t-q.t) <= .051
                    and all(r is p or distance(q, r) >= .7 for r in points)
                    and all(distance(q, r) >= .7 for r in out)):
                if policy.weight < 1:
                    offsets[tick, p.team] = (q.x_m-p.x_m, q.y_m-p.y_m)
                    out.append(p)
                else:
                    out.append(q)
                    stats["replaced"] += 1
                continue
            start, a = last.get(p.team, (-1, None))
            if policy.crowd and any(r is not p and distance(p, r) < policy.crowd for r in points):
                stats["crowded"] += 1
            elif (policy.cap is None
                  or future.get((tick, p.team, p.track), float("inf")) <= policy.cap
                  or (a and a.track == p.track and tick-start <= policy.cap
                      and not start < boundary <= tick)):
                out.append(p)
            else:
                stats["dropped"] += 1
        if policy.missing:
            for team, q in fixes.get(tick, {}).items():
                if team not in claims and all(distance(q, r) >= .8 for r in out):
                    out.append(q)
                    stats["recovered"] += 1
    if offsets:
        correct(result, offsets, boundary, policy, stats)
    if policy.bridge:
        bridge_gaps(result, boundary, policy.bridge, stats)
    return result, stats


def metrics(reference, bins):
    wide = evaluate.score(reference, bins, 1)
    close = evaluate.score(reference, bins, .5)
    n = wide["samples"]
    return dict(**wide, correct_05=close["correct"], accuracy=wide["correct"]/n,
                accuracy_05=close["correct"]/n, wrong_rate=wide["wrong"]/n,
                longest_swap_s=max((s["duration_s"] for s in swaps(reference, bins)), default=0))


def load_case(paths):
    comparison, *labels = paths
    data = json.loads(comparison.read_bytes())
    require(data["schema_version"] == 1, "unsupported comparison schema")
    match = data["match"]
    validate(match)
    require(data["crabbots_video"], "missing source fingerprint")
    verify_video(match, {"fingerprint": data["crabbots_video"]})
    primary, secondary = (evaluate.samples(load(restore(match, p) for p in data["runs"][name]))
                          for name in ("crabbots", "parallax"))
    truth = load(p for path in labels for p in adapters.truth(match, path))
    reference = evaluate.samples(truth, reference=True)
    require(reference, "no visible truth")
    boundary = round(match["clock"]["auto_s"]*10)
    return match["match_key"], primary, secondary, reference, boundary

def experiment(paths):
    comparison, *labels = paths
    key, primary, secondary, reference, boundary = load_case(paths)
    results = {}
    measured_scores = {}
    if primary and all(p.source == "unknown" for rows in primary.values() for p in rows):
        # Dropping unclassified points cannot establish a measured-only baseline.
        measured_scores[()] = None
    for name, policy in policies():
        bins, stats = fuse(primary, secondary, boundary, policy)
        measured = {t: [r for r in rows if r.source == "observed"] for t, rows in bins.items()}
        signature = tuple((t, tuple(rows)) for t, rows in measured.items() if rows)
        if signature not in measured_scores:
            measured_scores[signature] = metrics(reference, measured)
        results[name] = dict(policy=vars(policy), changes=dict(stats), all=metrics(reference, bins),
                             measured=measured_scores[signature])
    return dict(match_key=key, comparison_sha256=sha256(comparison),
                labels_sha256=[sha256(p) for p in labels], results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs="+", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = [experiment(paths) for paths in args.case]
        text = json.dumps(report, indent=2, allow_nan=False)
        if args.output:
            with args.output.open("x") as f:
                f.write(text)
        else:
            print(text)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
