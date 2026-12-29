"""Offline estimate rejection on fused 10 Hz bins, without reference labels."""

from collections import Counter
from dataclasses import replace

from .occlusion import Policy, distance, donors, fuse


def _contested(p, rows, fixes):
    # Check the final positions, including smoothed corrections and bridges.
    if any(q is not p and (distance(p, q) < .7 or
                           (p.team is not None and p.team == q.team)) for q in rows):
        return True
    # A competing detection may have been blocked by the estimate itself in
    # fuse(). Suppress only if it competes with the team's own spatial fit.
    nearby = {team: distance(p, q) for team, q in fixes.items()
              if abs(p.t - q.t) <= .051}
    own = nearby.get(p.team, float("inf"))
    return any(team != p.team and d < .8 and d <= own + .15
               for team, d in nearby.items())


def _anchors(bins):
    """Only unambiguous measurements; track IDs aren't shared across runs."""
    anchors = {}
    for tick, rows in bins.items():
        counts = Counter(p.team for p in rows)
        for p in rows:
            if p.source == "observed" and p.team is not None and counts[p.team] == 1:
                anchors[tick, p.team] = p
    return anchors


def _supported(p, tick, boundary, anchors):
    # Require a fix within one second and consistency with the closest fix on
    # each available side. Allow 6 m/s (as in bridge_gaps) plus localization
    # error. Never propagate support through estimates or across intermission.
    found = False
    for step in (-1, 1):
        for age in range(1, 11):
            t = tick + step * age
            if (t < boundary) != (tick < boundary):
                break
            q = anchors.get((t, p.team))
            if q is not None:
                if p.alliance != q.alliance or distance(p, q) > .35 + .6 * age:
                    return False
                found = True
                break
    return found


def refine(primary, secondary, boundary, policy):
    """Run base fusion, optionally filtering risky estimates on frozen evidence.

    In combined mode a rejection counts once, with conflict taking precedence.
    Actual donor measurements retained by fuse are not estimates.
    """
    options = dict(policy)
    mode = options.pop("mode")
    if mode not in ("base", "conflict", "anchor", "both", "fallback"):
        raise ValueError(f"unknown refinement mode: {mode}")
    config = Policy(missing=True, nearest=True, **options)
    if config.camera not in ("any", "corner"):
        raise ValueError(f"unknown camera: {config.camera}")
    if mode == "fallback":
        # A corner-only gate otherwise drops crowded estimates even on
        # main-only footage, where no corner correction is possible.
        if not donors(secondary, replace(config, camera="corner"), boundary):
            config = replace(config, camera="any", streak=max(2, config.streak),
                             crowd=0, radius=min(1., config.radius), bridge=0)
            mode = "base"
        else:
            mode = "conflict"
    bins, stats = fuse(primary, secondary, boundary, config)
    if mode == "base":
        return bins, stats

    conflict = mode in ("conflict", "both")
    fixes = donors(secondary, config, boundary) if conflict and config.radius else {}
    anchors = _anchors(bins) if mode in ("anchor", "both") else None
    for tick, rows in bins.items():
        kept = []
        for p in rows:
            if p.source in ("observed", "unknown"):
                kept.append(p)
            elif conflict and _contested(p, rows, fixes.get(tick, {})):
                stats["conflict"] += 1
            elif anchors is not None and not _supported(p, tick, boundary, anchors):
                stats["unsupported"] += 1
            else:
                kept.append(p)
        bins[tick] = kept
    return bins, stats
