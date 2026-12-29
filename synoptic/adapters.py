"""Read existing exports without importing either inference pipeline."""

import csv
import json
import math

from .contract import integer, number, point, require, verify_video


def rows(path):
    if path.suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ValueError("install pyarrow for Parquet or supply tracks.csv") from exc
        yield from pq.read_table(path).to_pylist()
    else:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream)


def crabbots(match, path, *, calibrated_only=False):
    for row in rows(path):
        if calibrated_only and str(row["calibrated"]).lower() not in ("true", "1"):
            continue
        frame = integer(row["frame"])
        require(abs(number(row["video_t_s"]) - frame / match["video"]["fps"]) < 0.001,
                "Crabbots video time mismatch")
        xy = row["x_m"], row["y_m"]
        if any(v in (None, "") or math.isnan(float(v)) for v in xy):
            continue  # unborn or expired track
        if "pos_source" in row:
            source = {0: "observed", 1: "interpolated", 2: "held"}[integer(row["pos_source"])]
        else:
            coast = str(row["is_coasting"]).lower()
            require(coast in ("true", "false", "1", "0"), "invalid is_coasting")
            source = "coasting" if coast in ("true", "1") else "observed"
        yield point(match, frame, row["track_id"], row["team"], row["alliance"], *xy,
                    source, ("main",) if source == "observed" else (), row.get("box_conf"),
                    row["identity_confidence"], row["match_time_s"])


def parallax(match, data):
    if data["schema"] == "parallax.showcase.match":
        require(data["version"] == 1 and data["event_key"] == match["event_key"]
                and data["match_key"] == match["match_key"]
                and data["alliances"] == match["alliances"], "wrong showcase match or roster")
        # The showcase video is a rendered replay. Robot frames index the original broadcast.
        require(data["source"].get("youtube_key") and match["video"].get("youtube_key")
                and data["source"].get("fps"), "missing showcase source")
        verify_video(match, data["source"])
        for robot in data["robots"]:
            team = robot["team_number"]
            for frame, x, y in zip(robot["frame"], robot["x"], robot["y"], strict=True):
                yield point(match, frame, f"team:{team}", team, robot["alliance"], x, y, "unknown")
        return
    require(data["schema_version"] == 3 and data["event_key"] == match["event_key"]
            and data["year"] == match["season"], "wrong Parallax version or event")
    if data["schema"] == "frc-vision-scorer.scouting-match":
        matches = [data["match"]]
    else:
        require(data["schema"] == "frc-vision-scorer.scouting-export", "unknown export type")
        matches = data["matches"]
    selected = [m for m in matches if m["match_key"] == match["match_key"]]
    require(len(selected) == 1, "missing or duplicate match")
    m = selected[0]
    require(m["alliances"] == match["alliances"], "Parallax roster mismatch")
    field = data["path_frame"]
    require(field["units"] == "m" and field["perspective"] == "absolute"
            and field["field_m"] == match["field_m"], "field frame mismatch")
    video = m["timeline"]["video"]
    require(video.get("fingerprint") or (video.get("youtube_key") and match["video"].get("youtube_key")
            and video.get("fps") and video.get("frame_count")),
            "missing Parallax video identity")
    verify_video(match, video)
    legend = data.get("camera_legend") or []
    for named, tracks in ((True, m["robots"]), (False, m.get("unidentified", []))):
        for robot in tracks:
            p = robot["path"] if named else robot
            team = robot["team_number"] if named else None
            track = f"team:{team}" if named else robot["track_id"]
            n = len(p["frame"])
            masks = p.get("cams")
            conf = p.get("det_conf")
            tracker = p.get("tracker_prob")
            for i, (frame, t, x, y, mask, score, prob) in enumerate(zip(
                    p["frame"], p["t"], p["x"], p["y"],
                    masks if masks is not None else [None] * n,
                    conf if conf is not None else [None] * n,
                    tracker if tracker is not None else [None] * n, strict=True)):
                cameras = []
                source = "unknown"
                if mask is not None and legend:
                    require(type(mask) is int and 0 <= mask < 1 << len(legend),
                            f"undefined camera mask at point {i}")
                    cameras = [name for j, name in enumerate(legend) if mask & (1 << j)]
                    source = "observed" if cameras else "coasting"
                yield point(match, frame, track, team, robot["alliance"], x, y,
                            source, cameras, score, source_t=t, tracker=prob)


def truth(match, path):
    data = json.loads(path.read_bytes())
    require(data["match_key"] == match["match_key"], "wrong truth match")
    require(data["team"] is not None and integer(data["team"]) > 0, "missing truth team")
    require(data["video"].get("fingerprint") == match["video"]["fingerprint"],
            "truth fingerprint mismatch")
    verify_video(match, data["video"])
    for row in data["keyframes"]:
        if row["state"] == "visible" and row.get("field_xy"):
            x, y = row["field_xy"]
            yield point(match, row["frame"], data["team"], data["team"],
                        data["alliance"], x, y, "visible")
