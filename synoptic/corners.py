"""Fill holes in a Synoptic run from synchronized, calibrated Parallax corners."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import json
from math import hypot
from pathlib import Path
import time

from . import adapters, cascade, models
from .contract import require

CORNERS = frozenset(("corner_left", "corner_right"))


def _distance(a, b):
    return hypot(a.x_m - b.x_m, a.y_m - b.y_m)


def index_main(main):
    frames = defaultdict(list)
    anchors = defaultdict(list)
    for p in main:
        frames[p.frame].append(p)
        if p.team is not None and p.source == "observed":
            anchors[p.team].append(p)
    for history in anchors.values():
        history.sort(key=lambda p: p.frame)
    return frames, anchors


def same_period(a, b, fps):
    return abs((a.t - b.t) - (a.frame - b.frame) / fps) < .05


def gap_anchor(history, p, fps, min_gap_s=.5):
    j = bisect_left(history, p.frame, key=lambda q: q.frame)
    nearby = [q for q in history[max(0, j - 1):j + 1] if same_period(p, q, fps)]
    if len(nearby) == 2 and (nearby[1].frame - nearby[0].frame) < min_gap_s * fps:
        return None, nearby, "short_gap"
    anchor = min(nearby, key=lambda q: abs(p.frame - q.frame), default=None)
    if (anchor is None or abs(anchor.frame - p.frame) > 5 * fps
            or (anchor.identity_confidence or 0) < .8 or anchor.alliance != p.alliance):
        return None, nearby, "unanchored"
    return anchor, nearby, None


def gap_fills(main, secondary, views, fps, field):
    """Return the original path plus measured fills and their identity evidence.

    Work in exact frame numbers. A named main-camera observation anchors the
    identity. Never borrow confidence from the corner detector to name a team.
    """
    frames, anchors = index_main(main)

    views = CORNERS.intersection(views)
    secondary = tuple(secondary)
    counts = Counter()
    candidates = defaultdict(list)
    claims = Counter((p.frame, p.team) for p in secondary if p.team is not None)
    for p in secondary:
        if p.source != "observed" or not p.cameras or not set(p.cameras) <= views:
            continue
        if p.team is None or claims[p.frame, p.team] != 1:
            counts["ambiguous"] += 1
        elif (p.detector_confidence or 0) < .5:
            counts["weak"] += 1
        elif not (0 <= p.x_m <= field[0] and 0 <= p.y_m <= field[1]):
            counts["outside"] += 1
        else:
            candidates[p.team].append(p)

    def plausible(a, b):
        # Allow a projection offset between views plus robot motion.
        return _distance(a, b) <= .6 + 6 * abs(a.frame - b.frame) / fps

    pending = defaultdict(list)
    for team, picks in candidates.items():
        history = anchors[team]
        picks.sort(key=lambda p: p.frame)
        for i, p in enumerate(picks):
            same = [q for q in frames[p.frame] if q.team == team]
            if len(same) > 1 or (same and same[0].source not in ("held", "coasting", "interpolated")):
                counts["main_present"] += 1
                continue
            if same:
                require(same[0].t == p.t, "inconsistent corner clock")
            # A single detection at a crossing cannot open a new track.
            if not any(q != p and abs(q.frame - p.frame) <= .25 * fps
                       and same_period(p, q, fps) and plausible(p, q)
                       for q in picks[max(0, i - 1):i + 2]):
                counts["isolated"] += 1
                continue
            anchor, nearby, reason = gap_anchor(history, p, fps)
            if reason or not all(plausible(p, q) for q in nearby):
                counts[reason or "unanchored"] += 1
                continue
            if any(q.team != team and _distance(p, q) < .7 for q in frames[p.frame]):
                counts["occupied"] += 1
                continue
            pending[p.frame].append((p, same[0] if same else None, anchor))

    changes = []
    for frame, proposals in sorted(pending.items()):
        original = frames[frame]
        slots = Counter(q.alliance for q in original)
        extra = Counter(p.alliance for p, old, _ in proposals if old is None)
        for p, old, anchor in proposals:
            if any(q != p and _distance(p, q) < .7 for q, _, _ in proposals):
                counts["conflict"] += 1
                continue
            if old is None and slots[p.alliance] + extra[p.alliance] > 3:
                counts["full"] += 1
                continue
            track = old.track if old else f"corner:{p.team}"
            new = replace(p, track=track, identity_confidence=anchor.identity_confidence)
            if old:
                original[original.index(old)] = new
            else:
                original.append(new)
            counts["replaced" if old else "added"] += 1
            changes.append(dict(point=asdict(new), previous=asdict(old) if old else None,
                                anchor_frame=anchor.frame, donor_track=p.track))
    return [p for f in sorted(frames) for p in frames[f]], changes, dict(counts)


def integrate(out, contract, main, result, video):
    """Validate both runs and retain a patch alongside the untouched main tracks."""
    from .__main__ import fingerprint
    start = time.monotonic()
    directory = out / "parallax"
    meta = json.loads((directory / "result.json").read_bytes())
    clock = out / "clock_samples.json"
    data = json.loads(clock.read_bytes())
    grid = data["tracking_grid"]
    require(meta["status"] == "completed" and not meta["error"]
            and meta["match_key"] == contract["match_key"]
            and meta["revision"] == models.PARALLAX_REV and meta["models"] == models.PARALLAX
            and meta["sha256"] == result["sha256"] == data["sha256"]
            and meta["settings"]["whole_match"]
            and meta["clock_sha256"] == models.sha256(clock), "wrong corner run")
    tracking = meta["tracking_grid"]
    require(tracking and grid == {k: v for k, v in tracking.items() if k != "parallax_step"}
            and grid["fps"] == result["fps"] and grid["frame_count"] == result["frame_count"]
            and grid["step"] > 0 and tracking["parallax_step"] > 0
            and tracking["parallax_step"] % grid["step"] == 0
            and all((p.frame - grid["first"]) % grid["step"] == 0 for p in main),
            "wrong corner frame grid")
    exported = json.loads((directory / "match.json").read_bytes())
    # Parallax serializes the video rate to four decimals, including 60000/1001.
    source = exported["match"]["timeline"]["video"]
    fp = fingerprint(video)
    require(source["fingerprint"] == fp and source["frame_count"] == grid["frame_count"]
            and source["fps"] in (grid["fps"], round(grid["fps"], 4)), "wrong corner video")
    source["fps"] = grid["fps"]
    match = dict(contract, video=dict(contract["video"], fingerprint=fp))
    points = [p for p in adapters.parallax(match, exported) if p is not None]
    require(points and all((p.frame - grid["first"]) % tracking["parallax_step"] == 0
                           for p in points), "unaligned corner tracks")
    views = sorted(CORNERS.intersection(meta["calibrated_views"]))
    merged, changes, counts = gap_fills(main, points, views, grid["fps"], match["field_m"])
    patch = dict(match_key=match["match_key"], sha256=result["sha256"], views=views,
                 job=meta["job"], counts=counts, changes=changes)
    (out / "corner_fills.json").write_text(json.dumps(patch, allow_nan=False))
    info = dict(views=views, counts=counts, fills=len(changes), seconds=time.monotonic()-start,
                parallax_seconds=meta["seconds"], peak_allocated_bytes=meta["peak_allocated_bytes"])
    return merged, info


if __name__ == "__main__":
    from .fusion import normalize
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--gap-only", action="store_true")
    args = parser.parse_args()
    request = json.loads(args.request.read_bytes())
    require(models.sha256(Path(request["path"])) == request["sha256"], "recording changed")
    request.setdefault("cascade", cascade.profile(v2_planning=True))
    request["gap_only" if args.gap_only else "corner_fill"] = True
    print(json.dumps(normalize(request, args.out)))
