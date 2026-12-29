"""Conservative play-time fusion of calibrated whole-match tracks."""

import json
from collections import Counter, defaultdict
from dataclasses import asdict
from math import hypot
from pathlib import Path

from .adapters import crabbots
from .contract import number, require, validate
from .models import CRABBOTS, CRABBOTS_REV


def load_main(request, out):
    result = json.loads((out / "result.json").read_text())
    match = request["match"]
    expected_cascade = request.get("cascade")
    require(result["match_key"] == match["match_key"] and result["sha256"] == request["sha256"]
            and result["models"] == CRABBOTS and result["revision"] == CRABBOTS_REV
            and result.get("cascade") == expected_cascade,
            "wrong recording or pipeline")
    require(0.5 <= number(result["calibrated_frac"]) <= 1 and result["landmarks"] >= 6
            and 0 <= number(result["calibration_rms_px"]) <= 8, "calibration gate failed")
    fps = number(result["fps"])
    require(abs(fps - request["fps"]) < .01, "stream rate mismatch")
    clock = result["clock"]
    contract = dict(match, schema_version=1, event_key=match["match_key"].split("_")[0],
                    season=int(match["match_key"][:4]), field_m=result["field_m"],
                    video=dict(fingerprint=result["sha256"], fps=fps,
                               frame_count=result["frame_count"]),
                    clock=dict(start_frame=round(clock["auto_start_s"] * fps),
                               auto_end_frame=round((clock["auto_start_s"] + clock["auto_s"]) * fps),
                               teleop_frame=round(clock["teleop_start_s"] * fps),
                               auto_s=clock["auto_s"], teleop_s=clock["teleop_s"]))
    validate(contract)
    path = out / "tracks.parquet"
    tracks = [p for p in crabbots(contract, path, calibrated_only=True) if p is not None]
    return result, contract, tracks


def normalize(request, out):
    result, contract, tracks = load_main(request, out)
    expected_cascade = request.get("cascade")
    corner_fill = request.get("corner_fill", False)
    gap_only = request.get("gap_only", False)
    require(not (gap_only and corner_fill), "choose one corner mode")
    require(gap_only or not request.get("recovery"), "recovery requires gap-only tracking")
    require(request.get("recovery") or not request.get("s4_crossings"), "S4 crossings require recovery")
    if gap_only:
        from .gap_detector import integrate
        main = tracks
        tracks, corner_info = integrate(out, contract, main, result, request.get("min_gap_s", .5))
        if request.get("recovery"):
            from . import recovery
            tracks, recovered = recovery.integrate(out, contract, main, tracks, request, result)
    elif corner_fill:
        from .corners import integrate
        tracks, corner_info = integrate(out, contract, tracks, result, Path(request["path"]))
    points = [asdict(p) for p in tracks if p.source == "observed"]
    require(points, "no calibrated observations")
    (out / "observations.json").write_text(json.dumps(points, allow_nan=False))
    details = dict(clock=contract["clock"], field_m=result["field_m"], fps=contract["video"]["fps"],
                   seconds=result["seconds"], peak_allocated_bytes=result["peak_allocated_bytes"],
                   observations=len(points))
    if expected_cascade:
        details.update(cascade=expected_cascade, cascade_metrics=result["cascade_metrics"])
    if corner_fill or gap_only:
        details["corner_fill"] = corner_info
        details["seconds"] += corner_info["parallax_seconds"] + corner_info["seconds"]
        details["peak_allocated_bytes"] = max(details["peak_allocated_bytes"],
                                              corner_info["peak_allocated_bytes"])
    if request.get("recovery"):
        details["recovery"] = recovered
        details["seconds"] += recovered["seconds"]
        details["peak_allocated_bytes"] = max(details["peak_allocated_bytes"],
                                              recovered["peak_allocated_bytes"])
    return details


def fuse(views):
    """At 10 Hz, pair only reciprocal, unambiguous observations across views.

    Each view contributes one real source frame per bin. Retain the anchor
    position, not an average across dissimilar camera errors or timestamps.
    """
    ticks = defaultdict(list)
    for view, points in sorted(views.items()):
        bins = defaultdict(lambda: defaultdict(list))
        for p in points:
            if p["source"] == "observed" and p["t"] is not None:
                bins[int(p["t"] * 10)][p["frame"]].append(p)
        for tick, frames in bins.items():
            frame = min(frames, key=lambda f: abs(frames[f][0]["t"] - (tick + .5) / 10))
            ticks[tick].append((view, frames[frame]))
    for tick, samples in sorted(ticks.items()):
        groups = []
        for view, points in samples:
            candidates = []
            for p in points:
                candidates.append([i for i, g in enumerate(groups)
                                   if p["alliance"] == g["alliance"] and
                                   hypot(p["x_m"] - g["x_m"], p["y_m"] - g["y_m"]) <= .8])
            counts = Counter(i for choices in candidates for i in choices)
            for p, choices in zip(points, candidates):
                if not choices:
                    g = dict(x_m=p["x_m"], y_m=p["y_m"], alliance=p["alliance"],
                             evidence=[], votes=set())
                    groups.append(g)
                elif len(choices) == 1 and counts[choices[0]] == 1:
                    g = groups[choices[0]]
                else:
                    continue
                evidence = dict(view=view, frame=p["frame"], track=p["track"])
                if p.get("cameras"):
                    evidence["cameras"] = p["cameras"]
                g["evidence"].append(evidence)
                if p["team"] is not None and (p["identity_confidence"] or 0) >= .8:
                    g["votes"].add(p["team"])
        claims = Counter(team for g in groups for team in g["votes"])
        for g in groups:
            votes = g.pop("votes")
            team = next(iter(votes)) if len(votes) == 1 else None
            g["team"] = team if claims[team] == 1 else None
        yield dict(tick=tick, robots=groups)
