"""V1 ablations. Run each phase independently, without access to labels."""

from collections import defaultdict
from math import hypot
from statistics import median

from .video_solvers import solve


def distance(a, b):
    return hypot(a["x"] - b["x"], a["y"] - b["y"])


def supplement(samples):
    """Supply S1 evidence to the path solver only where TrOCR abstained."""
    return {f: [dict(d, crab_read=d["crab_read"] or d["para_read"]) for d in rows]
            for f, rows in samples.items()}


def bridge(paths, fps, roster, *, estimate=False):
    """Fill short holes between two measured anchors, never chaining repairs."""
    output = {f: [d.copy() for d in rows] for f, rows in paths.items()}
    sides = {team: side for side, group in roster.items() for team in group}
    frames = sorted(paths)
    anchors = defaultdict(list)
    for i, f in enumerate(frames):
        for d in paths[f]:
            if d["team"] in sides and d.get("source", "observed") == "observed":
                anchors[d["team"]].append((i, d))
    proposals = defaultdict(list)
    for team, points in anchors.items():
        for (i, a), (j, b) in zip(points, points[1:]):
            span = frames[j] - frames[i]
            if j <= i + 1 or span > 1.25 * fps or distance(a, b) > .35 + 5 * span / fps:
                continue
            for f in frames[i+1:j]:
                t = (f - frames[i]) / span
                xy = {axis: a[axis] + t * (b[axis] - a[axis]) for axis in ("x", "y")}
                proposals[f].append(dict(xy, team=team, alliance=sides[team]))
    for f, candidates in proposals.items():
        for p in candidates:
            if any(distance(p, q) < .8 for q in candidates if q is not p):
                continue
            rows = output[f]
            if any(d["team"] == p["team"] or (d["team"] and distance(d, p) < .65)
                   for d in rows):
                continue
            nearby = [d for d in rows if not d["team"] and distance(d, p) < .55
                      and d["alliance"] in (None, p["alliance"])]
            if nearby:
                best = min(nearby, key=lambda d: distance(d, p))
                if any(d.get(key) and d[key][0] != p["team"] for d in nearby
                       for key in ("crab_read", "para_read")):
                    continue
                best.update(team=p["team"], track=str(p["team"]), attribution="bracket")
            elif estimate and not any(distance(d, p) < .65 for d in rows):
                rows.append(dict(p, track=str(p["team"]), source="interpolated"))
    return output


def consolidate(paths):
    """Combine unclaimed views with unambiguous nearby same-colour assignments."""
    output = {}
    for f, rows in paths.items():
        named = [d.copy() for d in rows if d["team"]]
        unmatched = []
        for row in rows:
            if row["team"]:
                continue
            options = sorted((distance(row, d), i) for i, d in enumerate(named)
                             if d["alliance"] == row["alliance"] and
                             (d["camera"] != row["camera"] or distance(row, d) < .4))
            if (not options or options[0][0] > .9 or
                    len(options) > 1 and options[1][0] - options[0][0] < .2):
                unmatched.append(row)
                continue
            target = named[options[0][1]]
            weight = .7 if row["camera"] == "main" else .3
            for axis in ("x", "y"):
                target[axis] += weight * (row[axis] - target[axis])
        output[f] = named + unmatched
    return output


def smooth(paths, fps):
    """Robust centre from symmetric pairs, without recursively using fitted positions."""
    by_team = defaultdict(list)
    output = {f: [d.copy() for d in rows] for f, rows in paths.items()}
    for f, rows in sorted(output.items()):
        for d in rows:
            if d["team"]:
                by_team[d["team"]].append((f, d, d.copy()))
    for track in by_team.values():
        for i, (f, d, original) in enumerate(track):
            predictions = []
            for j in range(1, min(i + 1, len(track) - i)):
                a, _, u = track[i-j]
                b, _, v = track[i+j]
                if max(f-a, b-f) > .3 * fps:
                    break
                if distance(u, v) <= 5.5 * (b-a) / fps + .45:
                    predictions.append({k: u[k] + (v[k]-u[k]) * (f-a) / (b-a)
                                        for k in ("x", "y")})
            if predictions:
                p = {k: median(row[k] for row in predictions) for k in ("x", "y")}
                if distance(p, original) <= 1.2:
                    for k in ("x", "y"):
                        d[k] = .25 * original[k] + .75 * p[k]
    return output


def confirm(paths, main, fps, *, temporal):
    """Prefer the main solver's position only when both solvers name the same team."""
    candidates = {}
    for f, rows in paths.items():
        for d in main[f]:
            team = d["team"]
            if not team:
                continue
            anchor = next((a for a in rows if a["team"] == team), None)
            if not anchor or anchor["camera"] == "main" or distance(anchor, d) > 3:
                continue
            if any(a["team"] and a is not anchor and distance(a, d) < .7 for a in rows):
                continue
            candidates[f, team] = d

    output = {}
    frames = sorted(paths)
    for i, f in enumerate(frames):
        rows = [d.copy() for d in paths[f]]
        used = set()
        for d in rows:
            team = d["team"]
            target = candidates.get((f, team))
            if not target:
                continue
            if distance(d, target) > 2:
                if not temporal or not 0 < i < len(frames)-1:
                    continue
                for g in (frames[i-1], frames[i+1]):
                    adjacent = candidates.get((g, team)) or next(
                        (a for a in paths[g] if a["team"] == team and a["camera"] == "main"), None)
                    dt = abs(f-g) / fps
                    if not adjacent or dt > .15 or distance(target, adjacent) > .45 + 5 * dt:
                        break
                else:
                    d.update(target)
                    used.add(tuple(target["box"]))
                continue
            d.update(target)
            used.add(tuple(target["box"]))
        output[f] = [d for d in rows if d["team"] or tuple(d["box"]) not in used]
    return output


def consensus(paths, dual, main, fps):
    """Compare assignments without changing geometry or dropping unknown robots."""
    conflicts = defaultdict(list)
    votes = {}
    for f, rows in paths.items():
        for d in rows:
            team = d["team"]
            if not team:
                continue
            support = 0
            for other in (dual, main):
                nearby = {u["team"] for u in other[f] if u["team"] and distance(d, u) < .8}
                if team in nearby:
                    support += 1
                elif nearby:
                    conflicts[team].append(f)
            votes[f, team] = support
    for name in ("V1i", "V1j", "V1k"):
        result = {}
        for f, rows in paths.items():
            result[f] = []
            for d in rows:
                team = d["team"]
                if team:
                    if name == "V1j":
                        reject = votes[f, team] < 2
                    elif name == "V1k":
                        reject = any(abs(f-g) <= .3 * fps for g in conflicts[team])
                    else:
                        reject = f in conflicts[team]
                    if reject:
                        d = dict(d, team=None, track=f"unknown/{f}/{len(result[f])}",
                                 attribution="abstained")
                result[f].append(d)
        yield name, result


def trials(samples, fps, roster):
    base = solve(1, samples, fps, roster)
    yield "V1", base
    dual = solve(1, supplement(samples), fps, roster)
    yield "V1a", dual
    yield "V1b", bridge(dual, fps, roster)
    yield "V1c", bridge(dual, fps, roster, estimate=True)
    fused = consolidate(base)
    yield "V1d", fused
    yield "V1e", bridge(fused, fps, roster, estimate=True)
    fitted = smooth(fused, fps)
    yield "V1f", bridge(fitted, fps, roster, estimate=True)
    main = solve(1, {f: [d for d in rows if d["camera"] == "main"]
                     for f, rows in samples.items()}, fps, roster)
    for label, temporal in (("V1g", False), ("V1h", True)):
        aligned = confirm(base, main, fps, temporal=temporal)
        fitted = smooth(consolidate(aligned), fps)
        repaired = bridge(fitted, fps, roster, estimate=True)
        yield label, repaired
    yield from consensus(repaired, dual, main, fps)
