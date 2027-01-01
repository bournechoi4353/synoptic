"""Estimate positions between sightings with a smooth curve, and say where nothing is known."""

from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import json
from math import hypot

from .corners import same_period

ESTIMATES = ("interpolated", "held", "coasting")
CURVE_S = 2.  # a shorter gap keeps the tracker's own estimate
UNKNOWN_S = 5.  # the longest gap that is filled from end to end
MAX_SPEED = 6.  # m/s, as for corner fills


def velocity(history, i, step, fps):
    """Mean speed over about half a second of sightings beside a gap, or None."""
    a, best = history[i], None
    j = i + step
    while 0 <= j < len(history) and abs(history[j].frame - a.frame) <= .75 * fps:
        b = history[j]
        # Two cameras can disagree by more than the robot moved.
        if b.cameras == a.cameras and same_period(a, b, fps) and abs(b.frame - a.frame) >= .25 * fps:
            if best is None or abs(abs(b.frame - a.frame) - .5 * fps) < abs(abs(best.frame - a.frame) - .5 * fps):
                best = b
        j += step
    if best is None:
        return None
    dt = (best.frame - a.frame) / fps
    v = (best.x_m - a.x_m) / dt, (best.y_m - a.y_m) / dt
    return v if hypot(*v) <= MAX_SPEED else None


def path(a, b, before, after, fps, field):
    """Return (position at a frame, method), or None when the sightings cannot be joined.

    A cubic Hermite curve. Its end speeds fade as the gap grows, because the
    speed at the edge says less and less about the middle.
    """
    seconds = (b.frame - a.frame) / fps
    dx, dy = b.x_m - a.x_m, b.y_m - a.y_m
    if hypot(dx, dy) > MAX_SPEED * seconds:
        return None
    reach = min(seconds, CURVE_S)
    (mx, my), (nx, ny) = ((v[0] * reach, v[1] * reach) if v else (dx, dy) for v in (before, after))

    def curve(frame):
        u = (frame - a.frame) / (b.frame - a.frame)
        s, m, n = u * u * (3 - 2 * u), u * (1 - u) ** 2, u * u * (u - 1)
        return a.x_m + s * dx + m * mx + n * nx, a.y_m + s * dy + m * my + n * ny

    def line(frame):
        u = (frame - a.frame) / (b.frame - a.frame)
        return a.x_m + u * dx, a.y_m + u * dy

    steps = max(2, round(seconds * 10))
    frames = [a.frame + (b.frame - a.frame) * i / steps for i in range(steps + 1)]
    points = [curve(f) for f in frames]
    if (all(0 <= x <= field[0] and 0 <= y <= field[1] for x, y in points)
            and all(hypot(q[0] - p[0], q[1] - p[1]) <= MAX_SPEED * seconds / steps
                    for p, q in zip(points, points[1:]))):
        return curve, "curve"
    return line, "line"


def refill(points, fps, field):
    """Return sightings and the estimates that remain, and how often each rule applied.

    Sightings never change. Nothing is added where the tracker has no estimate.
    An estimate survives within half of UNKNOWN_S of a sighting of the same robot
    in the same period. So a gap up to UNKNOWN_S stays filled, and a longer one
    keeps both ends and has an unknown middle.
    """
    def robot(p):
        # An estimate without a name belongs to its track, whatever name the sightings there have.
        return (p.alliance, "track", p.track) if p.team is None else (p.alliance, "team", p.team)

    histories = defaultdict(list)
    for p in points:
        if p.source == "observed":
            for key in {robot(p), robot(replace(p, team=None))}:
                histories[key].append(p)
    for history in histories.values():
        history.sort(key=lambda p: p.frame)
    paths, result, counts = {}, [], Counter()
    for p in points:
        if p.source not in ESTIMATES:
            result.append(p)
            continue
        history = histories.get(robot(p), [])
        j = bisect_left(history, p.frame, key=lambda q: q.frame)
        before, after = (history[i] if 0 <= i < len(history) and same_period(p, history[i], fps) else None
                         for i in (j - 1, j))
        near = min((q for q in (before, after) if q), key=lambda q: abs(q.frame - p.frame), default=None)
        if near is None or abs(near.frame - p.frame) > UNKNOWN_S / 2 * fps:
            counts["unknown"] += 1
            continue
        # The tracker gives estimates no confidence. The name rests on the sighting.
        p = replace(p, identity_confidence=near.identity_confidence)
        if before and after and after.frame - before.frame > CURVE_S * fps:
            key = robot(p), j
            if key not in paths:
                paths[key] = path(before, after, velocity(history, j - 1, -1, fps),
                                  velocity(history, j, 1, fps), fps, field)
            if paths[key] is None:
                counts["too_fast"] += 1
                continue
            at, method = paths[key]
            x, y = at(p.frame)
            p = replace(p, x_m=x, y_m=y, source="interpolated")
            counts[method] += 1
        else:
            counts["kept"] += 1
        result.append(p)
    return result, dict(counts)


def integrate(out, contract, tracks):
    """Write the estimates beside the observations, which stay measurements only."""
    filled, counts = refill(tracks, contract["video"]["fps"], contract["field_m"])
    estimates = [asdict(p) for p in filled if p.source in ESTIMATES]
    (out / "filled.json").write_text(json.dumps(estimates, allow_nan=False))
    return dict(positions=len(estimates), counts=counts)


def replay(frames, views):
    """At 10 Hz, list estimates of robots that no view sees at that moment.

    Kept apart from the fused frames, so no reader can take one for a sighting.
    """
    seen = {f["tick"]: f["robots"] for f in frames}
    ticks = defaultdict(list)
    for view, points in sorted(views.items()):
        bins = defaultdict(lambda: defaultdict(list))
        for p in points:
            bins[int(p["t"] * 10)][p["frame"]].append(p)
        for tick, choices in bins.items():
            frame = min(choices, key=lambda f: abs(choices[f][0]["t"] - (tick + .5) / 10))
            for p in choices[frame]:
                team = p["team"] if (p["identity_confidence"] or 0) >= .8 else None
                taken = seen.get(tick, []) + ticks[tick]
                if any(team is not None and q["team"] == team or q["alliance"] == p["alliance"]
                       and hypot(q["x_m"] - p["x_m"], q["y_m"] - p["y_m"]) <= .8 for q in taken):
                    continue
                ticks[tick].append(dict(x_m=p["x_m"], y_m=p["y_m"], alliance=p["alliance"], team=team,
                                        source=p["source"], view=view, frame=frame))
    return [dict(tick=tick, robots=robots) for tick, robots in sorted(ticks.items()) if robots]
