"""Cross-check Parallax launch detections against a published Crabbots view."""

import gzip
import json
from math import hypot
import uuid

from .contract import number, require
from .models import PARALLAX, PARALLAX_REV, sha256


def candidates(data, fuel, view):
    """Only direct, unambiguous same-frame corroboration; no score attribution."""
    by_frame = {}
    for frame in data["frames"]:
        for robot in frame["robots"]:
            for ref in robot["evidence"]:
                if ref["view"] == view:
                    by_frame.setdefault(ref["frame"], []).append((frame["tick"], robot))
    events = []
    seen = set()
    for sample in fuel["frames"]:
        source = sample["frame_num"]
        require(type(source) is int and source >= 0 and source not in seen, "invalid fuel frame")
        seen.add(source)
        robots = by_frame.get(source, [])
        for launch in sample.get("launches") or []:
            kind = launch["action"]
            if kind not in ("passing", "shooting") or launch.get("has_box") is not True:
                continue
            near = [(tick, r) for tick, r in robots if
                    hypot(number(launch["x"])-r["x_m"], number(launch["y"])-r["y_m"]) <= .8]
            if len(near) != 1:
                continue
            tick, robot = near[0]
            team = robot["team"]
            if team is None or str(team) != str(launch["robot"]) or robot["alliance"] != launch["alliance"]:
                continue
            score = number(launch["shoot_score" if kind == "shooting" else "pass_score"])
            if score > 0:
                events.append(dict(team=team, frame=source, tick=tick, kind=kind, detector_score=score))
    return events


def ingest(root, state, directory):
    result = json.loads((directory / "result.json").read_bytes())
    key, view = result["match_key"], result["sha256"]
    require(result["status"] == "completed" and result["revision"] == PARALLAX_REV
            and result["models"] == PARALLAX and "main" in result["calibrated_views"],
            "unverified Parallax run")
    match = next((m for m in state["matches"] if m["match_key"] == key), None)
    require(match and match.get("report") and view in match["published_views"],
            "no published view for recording")
    paths = (root / match["report"]).with_name("paths.json")
    data = json.loads(paths.read_bytes())
    fuel_path = directory / "floor_fuel.json.gz"
    with gzip.open(fuel_path, "rb") as stream:
        fuel = json.load(stream)
    meta = fuel["meta"]
    require(fuel["version"] == 1 and meta["match_key"] == key and meta["event_key"] == state["event_key"]
            and meta["replay_id"] == result["job"] and fuel["field_m"] == data["views"][view]["field_m"],
            "fuel replay mismatch")
    report = dict(version=1, match_key=key, view=view, job=result["job"], revision=result["revision"],
                  source_sha256=sha256(fuel_path), samples=candidates(data, fuel, view))
    target = paths.with_name(f"launches-{view}.json")
    temp = target.with_suffix(f".{uuid.uuid4().hex}.tmp")
    temp.write_text(json.dumps(report, allow_nan=False), encoding="utf8")
    temp.replace(target)
