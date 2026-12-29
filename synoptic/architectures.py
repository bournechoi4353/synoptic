"""Offline video architecture comparisons. No reference data enters predict()."""

from collections import Counter, defaultdict
from math import dist, hypot
from statistics import median

from .video_solvers import solve
from .video_tracks import track


def gap(a, b):
    return hypot(a["x"]-b["x"], a["y"]-b["y"])


def compatible(a, b):
    return not a["alliance"] or not b["alliance"] or a["alliance"] == b["alliance"]


def channel(d):
    return d["engine"], d["camera"]


def read(row, version, roster):
    keys = ("crab_read",) if version == 3 else ("para_read",) if version == 4 else (
        "crab_read", "para_read")
    votes = Counter()
    for key in keys:
        result = row[key]
        if result:
            team, confidence = result
            if any(team in teams and row["alliance"] in (None, side)
                   for side, teams in roster.items()):
                votes[team] += confidence
    return votes


def region(d, version):
    if version == 12:
        return channel(d), int(d["x"]//4), int(d["y"]//4)
    return d["camera"]


def reliability(samples, version):
    # Agreement with a different view is a proxy, not detector ground truth.
    seen, agreed = Counter(), Counter()
    for rows in samples.values():
        for d in rows:
            key = region(d, version)
            seen[key] += 1
            if any((o["camera"] != d["camera"] if version == 11 else channel(o) != channel(d))
                   and compatible(o, d) and gap(o, d) < .55 for o in rows):
                agreed[key] += 1
    return {k: (agreed[k]+2)/(n+4) for k, n in seen.items()}


def merge(rows, version, roster, trust):
    groups = []
    def weight(d):
        return max(.001, d["score"] * trust.get(region(d, version), 1))

    for d in sorted(rows, key=weight, reverse=True):
        cluster = min((g for g in groups if all(channel(o) != channel(d)
                       and compatible(o, d) and gap(o, d) < .78 for o in g)),
                      key=lambda g: gap(g[0], d), default=None)
        if cluster is None:
            groups.append([d])
        else:
            cluster.append(d)
    for group in groups:
        best = group[0].copy()
        votes = Counter()
        for d in group:
            for team, score in read(d, version, roster).items():
                votes[team] += score * weight(d)
        ranked = votes.most_common()
        margin = ranked[0][1] - (ranked[1][1] if len(ranked) > 1 else 0) if ranked else 0
        total = sum(map(weight, group))
        confidence = min(1., margin / total)
        if version != 12:
            for axis in ("x", "y"):
                best[axis] = sum(weight(d)*d[axis] for d in group) / total
        if version in (19, 20):
            spread = max(gap(d, best) for d in group)
            confidence *= max(0., 1 - spread)
        team = ranked[0][0] if confidence >= (.55 if version in (19, 20) else .25) else None
        yield dict(best, team=team, confidence=confidence if team else 0.)


def register(samples, paths):
    # Fit bounded translation residuals to repeatedly matched trajectories.
    offsets = defaultdict(list)
    for f, rows in samples.items():
        for d in rows:
            if channel(d) == ("crab", "main"):
                continue
            matches = [p for p in paths[f] if p["team"] and p["source"] == "observed"
                       and compatible(p, d) and gap(p, d) < .65]
            if len(matches) == 1:
                p = matches[0]
                offsets[channel(d)].append((p["x"]-d["x"], p["y"]-d["y"]))
    shifts = {k: tuple(map(median, zip(*v))) for k, v in offsets.items() if len(v) >= 10}
    return {f: [dict(d, x=d["x"]+shifts.get(channel(d), (0, 0))[0],
                     y=d["y"]+shifts.get(channel(d), (0, 0))[1]) for d in rows]
            for f, rows in samples.items()}


def temporal(samples, fps):
    # Only pool observations bracketed by same-class neighbors. Never add a detection.
    frames = sorted(samples)
    output = samples.copy()
    for a, b, c in zip(frames, frames[1:], frames[2:]):
        if c-a > fps*.25:
            continue
        output[b] = []
        for d in samples[b]:
            neighbors = [min((o for o in samples[t] if compatible(o, d)
                              and gap(o, d) < .7 and (not d["team"] or not o["team"]
                              or d["team"] == o["team"])), key=lambda o: gap(o, d),
                             default=None) for t in (a, c)]
            if all(neighbors):
                d = dict(d)
                for axis in ("x", "y"):
                    d[axis] = .5*d[axis]+.25*sum(o[axis] for o in neighbors)
            output[b].append(d)
    return output


def predict(version, samples, fps, roster):
    if version not in range(1, 21):
        raise ValueError("architecture must be V1–V20")
    if version <= 2:
        return solve(version, samples, fps, roster)
    if version in (16, 20):
        # Use the fieldward normal from the broadcast main camera to convert
        # near-edge contacts to centres. Crabbots main already does this.
        samples = {f: [dict(d, y=d["y"]+.35) if channel(d) == ("para", "main")
                       else d for d in rows] for f, rows in samples.items()}
    mode = 12 if version == 20 else version
    trust = reliability(samples, mode) if mode in (11, 12) else {}
    for step in range(3 if version in (18, 20) else 1):
        merged = {f: list(merge(rows, version, roster, trust)) for f, rows in samples.items()}
        if version in (17, 20):
            merged = temporal(merged, fps)
        if version == 3:
            for rows in merged.values():
                for d in rows:
                    d["embedding"] = []
        if version <= 5:
            # Short-range position association; no graph or gap reconstruction.
            previous, counter, result = [], 0, {}
            for f in sorted(merged):
                rows = merged[f]
                for d in rows:
                    parent = min((o for o in previous if compatible(o, d)
                                  and gap(o, d) < .8 and f-o["frame"] <= fps*.2),
                                 key=lambda o: gap(o, d), default=None)
                    if parent:
                        previous.remove(parent)
                        if version >= 4 and not d["team"] and parent["team"] and d["embedding"] \
                                and parent["embedding"] and dist(d["embedding"], parent["embedding"]) < .5:
                            d["team"] = parent["team"]
                        d["track"] = parent["track"]
                    else:
                        counter += 1
                        d["track"] = str(counter)
                    d.update(frame=f, source="observed")
                previous = rows.copy()
                result[f] = rows
            return result
        backend = version if version in (6, 7, 8, 9, 10, 13, 15) else 15 if version == 20 else 10
        if version == 14:
            backend = 13
            # Cross-view prototypes use OCR-supported appearances from other panels.
            exemplars = defaultdict(list)
            for rows in merged.values():
                for d in rows:
                    if d["team"] and d["confidence"] >= .85 and d["embedding"]:
                        exemplars[d["team"], d["camera"]].append(d["embedding"])
            prototypes = {k: tuple(map(median, zip(*v))) for k, v in exemplars.items() if len(v) >= 2}
            for rows in merged.values():
                for d in rows:
                    if d["team"] or not d["embedding"]:
                        continue
                    candidates = {team for (team, cam), vector in prototypes.items()
                                  if cam != d["camera"] and dist(vector, d["embedding"]) < .4
                                  and team in roster.get(d["alliance"], [])}
                    if len(candidates) == 1:
                        d.update(team=candidates.pop(), confidence=.6)
        paths = track(backend, merged, fps, roster)
        if step < 2 and version in (18, 20):
            samples = register(samples, paths)
    return paths
