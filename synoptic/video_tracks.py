"""Offline association on merged field detections, independent of camera IDs.

Frames are source frame numbers, not consecutive sample indices. Only supplied
frames can receive estimates. Distances, velocities and times use m, m/s and s.
"""

from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from math import isfinite, sqrt
from operator import mul


@dataclass
class _Fix:
    frame: int
    row: dict
    pos: complex
    color: str | None
    read: int | None
    feature: list | tuple


def _fix(frame, row, colors):
    pos = complex(row["x"], row["y"])
    if not isfinite(abs(pos)):
        raise ValueError("non-finite field position")
    color, read = row.get("alliance"), row.get("team")
    if read not in colors or (color and colors[read] != color):
        read = None
    vector = row.get("embedding") or ()
    norm = sqrt(sum(map(mul, vector, vector)))
    # Embedder output is normally unit length; share those 1024-float lists.
    feature = vector if abs(norm - 1) < 1e-5 else (
        tuple(x / norm for x in vector) if norm else ())
    return _Fix(frame, row, pos, color, read, feature)


def _cosine(a, b):
    if not a or len(a) != len(b):
        return None
    return sum(map(mul, a, b))


def _velocity(a, b, fps):
    return (b.pos - a.pos) * fps / (b.frame - a.frame)


def _edge(version, prev, a, b, after, fps):
    """Benefit of continuing rather than starting a new path; zero forbids it."""
    if a.color and b.color and a.color != b.color:
        return 0
    dt = (b.frame - a.frame) / fps
    delta = b.pos - a.pos
    if abs(delta) > .35 + (6 if version >= 8 else 9) * dt:
        return 0

    errors = []
    for p, q in ((prev, a), (b, after)):
        if p is None or q is None:
            continue
        span = (q.frame - p.frame) / fps
        residual = abs(delta - _velocity(p, q, fps) * dt)
        # Acceleration between interval midpoints, with an allowance for
        # localization error in both the velocity and the new measurement.
        if version >= 8 and residual > .22 * (1 + dt / span) + 7 * dt * (span + dt):
            return 0
        errors.append(residual)

    error = sum(errors) / len(errors) if errors else abs(delta)
    gain = 1.25 - (.8 * error + .2 * abs(delta)) / (.35 + 5 * dt)
    if version != 13:  # V13 does not let appearance or OCR steer geometry.
        similarity = _cosine(a.feature, b.feature)
        if similarity is not None:
            gain += .55 * (similarity - .5)
        if a.read and b.read:
            strength = min(a.row["confidence"], b.row["confidence"])
            gain += strength * (.6 if a.read == b.read else -1)
    return max(0, gain)


def _assign(edges, width):
    """Bounded k-best one-to-one extensions, including unmatched detections."""
    states = [(0., 0, ())]
    for choices in edges:
        expanded = []
        for score, used, links in states:
            expanded.append((score, used, links + (-1,)))
            for i, gain in choices:
                if gain and not used & (1 << i):
                    expanded.append((score + gain, used | (1 << i), links + (i,)))
        expanded.sort(key=lambda s: -s[0])
        states = expanded[:32]
    return [(score, links) for score, _, links in states[:width]]


def _tracklets(version, batches, fps):
    # Each beam member carries its own velocities and alliance constraints.
    # Backpointers avoid copying complete tracks at every ambiguous crossing.
    width = 6 if version == 15 else 1
    beam = [(0., (), (), None)]
    previous = ()
    for batch in batches:
        candidates = []
        for total, parents, colors, history in beam:
            edges = []
            for b in batch:
                choices = []
                for i, a in enumerate(previous):
                    if b.frame - a.frame > .65 * fps or (
                            colors[i] and b.color and colors[i] != b.color):
                        continue
                    gain = _edge(version, parents[i], a, b, None, fps)
                    if gain:
                        choices.append((i, gain))
                edges.append(choices)
            for score, links in _assign(edges, width):
                candidates.append((total + score, links, colors, history))
        beam = []
        seen = set()
        for total, links, colors, history in sorted(candidates, key=lambda c: -c[0]):
            inherited = tuple(b.color or (colors[i] if i >= 0 else None)
                              for b, i in zip(batch, links))
            # Histories with the same motion state have identical futures.
            key = links, inherited
            if key in seen:
                continue
            seen.add(key)
            parents = tuple(previous[i] if i >= 0 else None for i in links)
            beam.append((total, parents, inherited, (links, history)))
            if len(beam) == width:
                break
        previous = batch

    history = beam[0][-1]
    steps = []
    while history:
        links, history = history
        steps.append(links)
    paths, active = [], []
    for batch, links in zip(batches, reversed(steps)):
        current = []
        for fix, i in zip(batch, links):
            if i < 0:
                path = []
                paths.append(path)
            else:
                path = active[i]
            path.append(fix)
            current.append(path)
        active = current
    return paths


def _crowded(fix, by_frame):
    return any(other is not fix and abs(other.pos - fix.pos) < 1.25
               for other in by_frame[fix.frame])


def _stitch(version, paths, by_frame, fps):
    """Tracklet DAG: score candidate exits/entries across every camera pair."""
    starts = [p[0].frame for p in paths]
    edges = []
    for i, left in enumerate(paths):
        a = left[-1]
        prev = left[-2] if len(left) > 1 else None
        for j in range(bisect_right(starts, a.frame), len(paths)):
            right = paths[j]
            b = right[0]
            dt = (b.frame - a.frame) / fps
            if dt > 1.5:
                break
            after = right[1] if version >= 7 and len(right) > 1 else None
            # Longer disappearances need evidence of a possible blocker and
            # measured motion at both ends, not just a similar-looking crop.
            if dt > .65 and not (version >= 9 and prev and after and
                                 (_crowded(a, by_frame) or _crowded(b, by_frame))):
                continue
            gain = _edge(version, prev, a, b, after, fps)
            if gain > .25 * dt:
                edges.append((.25 * dt - gain, i, j))

    colors = [next((f.color for f in p if f.color), None) for p in paths]
    successor, predecessor = {}, {}
    for _, i, j in sorted(edges):
        if i in successor or j in predecessor:
            continue
        start = i
        while start in predecessor:
            start = predecessor[start]
        if colors[start] and colors[j] and colors[start] != colors[j]:
            continue
        colors[start] = colors[start] or colors[j]
        successor[i], predecessor[j] = j, i
    for i, path in enumerate(paths):
        if i not in predecessor:
            while i in successor:
                i = successor[i]
                path.extend(paths[i])
            yield path


def _votes(paths, colors, appearance):
    # Learn per-team appearance only from strong direct reads, never estimates.
    exemplars = {}
    if appearance:
        for path in paths:
            for f in path:
                if f.read and f.feature and f.row["confidence"] >= .85:
                    exemplars.setdefault(f.read, f.feature)
    for path in paths:
        color = next((f.color for f in path if f.color), None)
        votes = Counter()
        for f in path:
            if f.read and (not color or colors[f.read] == color):
                votes[f.read] += f.row["confidence"]
            if exemplars and f.feature and not f.read:
                for team, feature in exemplars.items():
                    if not color or colors[team] == color:
                        similarity = _cosine(f.feature, feature)
                        if similarity is not None and similarity > .9:
                            votes[team] += .4 * (similarity - .9) / .1
        yield {team: weight for team, weight in votes.items() if weight >= .5}


def _identities(version, paths, colors):
    votes = list(_votes(paths, colors, version >= 13))
    if version < 10:
        result = []
        for scores in votes:
            best = max(scores.values(), default=0)
            winners = [t for t, score in scores.items() if score == best]
            result.append(winners[0] if len(winners) == 1 else None)
        return result

    # Interval DP over the match. A state records when each team becomes
    # available again. Keep the best score per state, intersecting assignment
    # bitsets on ties so equally supported solutions do not invent a winner.
    teams = tuple(colors)
    states = {(None,) * len(teams): (0., (0,) * len(teams))}
    for i, (path, scores) in enumerate(zip(paths, votes)):
        if not scores:
            continue
        updated = {}
        for ends, (total, labels) in states.items():
            free = tuple(e if e is not None and e >= path[0].frame else None for e in ends)
            options = [(free, total, labels)]
            for team, weight in scores.items():
                j = teams.index(team)
                if free[j] is None:
                    end = free[:j] + (path[-1].frame,) + free[j+1:]
                    named = labels[:j] + (labels[j] | (1 << i),) + labels[j+1:]
                    options.append((end, total + weight, named))
            for key, score, named in options:
                old = updated.get(key)
                if old is None or score > old[0] + 1e-8:
                    updated[key] = score, named
                elif abs(score - old[0]) <= 1e-8:
                    updated[key] = score, tuple(a & b for a, b in zip(named, old[1]))
        states = updated
    best = max(score for score, _ in states.values())
    optimal = [labels for score, labels in states.values() if best - score <= 1e-8]
    return [next((team for j, team in enumerate(teams)
                  if all(labels[j] & (1 << i) for labels in optimal)), None)
            for i in range(len(paths))]


def _bridge(version, path, i, u):
    a, b = path[i:i+2]
    linear = a.pos + u * (b.pos - a.pos)
    if version < 9 or i == 0 or i + 2 == len(path):
        return linear
    # Cubic Hermite prediction with endpoint velocities; fall back to the
    # chord if projection noise would create an implausible excursion.
    span = b.frame - a.frame
    delta = b.pos - a.pos
    incoming = _velocity(path[i-1], a, span)
    outgoing = _velocity(b, path[i+2], span)
    correction = u * (1-u) * ((1-u) * (incoming - delta) - u * (outgoing - delta))
    return linear + correction if abs(correction) <= .6 else linear


def track(version: int, samples: dict[int, list[dict]], fps: float,
          roster: dict) -> dict[int, list[dict]]:
    """Link already merged detections; preserve raw observations and sample grid."""
    if version not in (6, 7, 8, 9, 10, 13, 15):
        raise ValueError("unsupported tracking version")
    if not isfinite(fps) or fps <= 0:
        raise ValueError("expected positive finite fps")
    colors = {team: color for color in ("red", "blue")
              for team in roster[color] if team is not None}
    frames = sorted(samples)
    batches = {f: [_fix(f, row, colors) for row in samples[f]] for f in frames}
    paths = _tracklets(version, list(batches.values()), fps)
    paths = list(_stitch(version, paths, batches, fps))
    identities = _identities(version, paths, colors)
    output = {f: [] for f in frames}
    for number, (path, team) in enumerate(zip(paths, identities)):
        name = str(number)
        color = colors.get(team) or next((f.color for f in path if f.color), None)
        for i, fix in enumerate(path):
            output[fix.frame].append(dict(fix.row, source="observed", track=name,
                                          team=team, alliance=color))
            if version < 7 or i + 1 == len(path):
                continue
            end = path[i+1].frame
            for frame in frames[bisect_right(frames, fix.frame):bisect_right(frames, end-1)]:
                pos = _bridge(version, path, i, (frame - fix.frame) / (end - fix.frame))
                output[frame].append(dict(x=pos.real, y=pos.imag, team=team, track=name,
                                          alliance=color, source="interpolated",
                                          confidence=0., score=0.))
    if version < 10:
        for rows in output.values():
            claims = Counter(r["team"] for r in rows)
            for row in rows:
                if claims[row["team"]] > 1:
                    row["team"] = None
    return output
