"""Associate normalized runs of the same verified recording, without inference.

Use exact source frames, not export-specific clocks or rounded evaluator bins.
The caller must verify video and roster at import: Point carries no match ID.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from math import hypot

from .contract import Point, require

MAX_DISTANCE_M = .8


@dataclass(frozen=True)
class Association:
    """Raw candidates and the specific evidence used for each output field."""
    point: Point
    primary: tuple[Point, ...]
    secondary: tuple[Point, ...]
    decision: str

    position_source: Point | None = None
    identity_source: Point | None = None


def _components(left, right):
    """Connected candidate sets; only 1:1 edges are safe associations."""
    points = left + right
    edges = [[] for _ in points]
    for i, p in enumerate(left):
        for j, q in enumerate(right, len(left)):
            if (p.alliance == q.alliance
                    and hypot(p.x_m - q.x_m, p.y_m - q.y_m) <= MAX_DISTANCE_M):
                edges[i].append(j)
                edges[j].append(i)
    seen = set()
    for start in range(len(points)):
        if start in seen:
            continue
        pending = [start]
        group = ([], [])
        while pending:
            i = pending.pop()
            if i not in seen:
                seen.add(i)
                group[int(i >= len(left))].append(points[i])
                pending.extend(edges[i])
        yield tuple(group[0]), tuple(group[1])


def _rank(points):
    return sum(p.source == "observed" for p in points), len(points)


def _associations(primary, secondary):
    """Keep original candidates, including rejected alternatives at crossings.

    Prefer the side with more measurements, then more positions, then primary.
    Never average coordinates or promote an estimate's label to a measurement.
    Confidence fields belong to their original tasks; tracker probability isn't
    identity confidence. Track IDs are scoped to the position's originating run.
    """
    frames = defaultdict(lambda: ([], []))
    for side, run in enumerate((primary, secondary)):
        for p in run:
            if p is not None:  # adapters skip non-play time with None
                frames[p.frame][side].append(p)

    for frame, (left, right) in sorted(frames.items()):
        points = left + right
        require(all(p.t == points[0].t for p in points),
                f"inconsistent play time at frame {frame}")
        # A contested label still blocks its assignment elsewhere in this frame.
        claims = Counter()
        groups = list(_components(left, right))
        for a, b in groups:
            claims.update({p.team for p in a + b if p.team is not None})
        for a, b in groups:
            side, anchors = ("secondary", b) if _rank(b) > _rank(a) else ("primary", a)
            labels = {p.team for p in a + b if p.team is not None}
            for anchor in anchors:
                identity = None
                if max(len(a), len(b)) > 1:
                    decision = "ambiguous"
                elif len(labels) > 1:
                    decision = "conflict"
                elif any(claims[team] > 1 for team in labels):
                    decision = "duplicate"
                elif anchor.team is not None:
                    identity = anchor
                    decision = "retained"
                else:
                    identity = next((p for p in a + b
                                     if p.source == "observed" and p.team is not None), None)
                    decision = "recovered" if identity else "unknown"
                point = replace(anchor, track=f"{side}:{anchor.track}",
                                team=identity.team if identity else None,
                                identity_confidence=identity.identity_confidence if identity else None)
                yield Association(point, a, b, decision, anchor, identity)

def combine_with_evidence(primary, secondary) -> list[Association]:
    """Return fused points alongside their source observations and decisions."""
    return list(_associations(primary, secondary))


def combine(primary, secondary) -> list[Point]:
    """Return a new normalized run in source frame order for evaluate.compare."""
    return [item.point for item in _associations(primary, secondary)]


def selective(primary, secondary):
    """Use the secondary detector only to replace corroborated estimates.

    No new labels: require unique agreement on the team, position and frame.
    Keep the measured donor's provenance and confidence, never the estimate's.
    """
    frames = defaultdict(list)
    for p in secondary:
        if p is not None and p.source == "observed":
            frames[p.frame].append(p)
    anchors = defaultdict(list)
    for p in primary:
        if p is not None:
            anchors[p.frame].append(p)
    for frame, left in sorted(anchors.items()):
        right = frames[frame]
        claims = Counter(p.team for p in left + right)
        for a, b in _components(left, right):
            if (len(a) == len(b) == 1 and a[0].team is not None and a[0].team == b[0].team
                    and a[0].t == b[0].t and claims[a[0].team] == 2
                    and a[0].source in ("coasting", "held", "interpolated")):
                yield replace(b[0], track="secondary:" + b[0].track)
            else:
                for p in a:
                    yield replace(p, track="primary:" + p.track)
