"""Conservative play-time fusion of calibrated whole-match tracks."""

import json
from collections import Counter, defaultdict
from dataclasses import asdict
from math import hypot

from .adapters import crabbots
from .contract import number, require, validate
from .models import CRABBOTS, CRABBOTS_REV


def normalize(request, out):
    result = json.loads((out / "result.json").read_text())
    match = request["match"]
    require(result["match_key"] == match["match_key"] and result["sha256"] == request["sha256"]
            and result["models"] == CRABBOTS and result["revision"] == CRABBOTS_REV,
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
    points = [asdict(p) for p in crabbots(contract, path, calibrated_only=True)
              if p is not None and p.source == "observed"]
    require(points, "no calibrated observations")
    (out / "observations.json").write_text(json.dumps(points, allow_nan=False))
    return dict(clock=contract["clock"], field_m=result["field_m"], fps=fps,
                seconds=result["seconds"], peak_allocated_bytes=result["peak_allocated_bytes"],
                observations=len(points))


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
                g["evidence"].append(dict(view=view, frame=p["frame"], track=p["track"]))
                if p["team"] is not None and (p["identity_confidence"] or 0) >= .8:
                    g["votes"].add(p["team"])
        claims = Counter(team for g in groups for team in g["votes"])
        for g in groups:
            votes = g.pop("votes")
            team = next(iter(votes)) if len(votes) == 1 else None
            g["team"] = team if claims[team] == 1 else None
        yield dict(tick=tick, robots=groups)
