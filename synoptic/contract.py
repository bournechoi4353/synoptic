"""Synoptic v1: source frames are authoritative, never pipeline-specific clocks."""

import math
from dataclasses import dataclass


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    require(not isinstance(value, bool), "expected number, not boolean")
    value = float(value)
    require(math.isfinite(value), "non-finite measurement")
    return value


def integer(value):
    value = number(value)
    require(value.is_integer(), "expected integer")
    return int(value)


def validate(match):
    require(match["schema_version"] == 1, "unsupported match schema")
    require(match["event_key"] and match["match_key"] and match["season"], "missing match ID")
    roster = match["alliances"]
    teams = [t for color in ("red", "blue") for t in roster[color] if t is not None]
    require(all(len(roster[c]) == 3 for c in ("red", "blue"))
            and len(set(teams)) == len(teams) and all(type(t) is int and t > 0 for t in teams),
            "invalid roster")
    video, clock = match["video"], match["clock"]
    fps = number(video["fps"])
    require(video["fingerprint"] and fps > 0, "missing video fingerprint or invalid FPS")
    for encode in match.get("aligned_encodes", []):
        require(encode["fingerprint"] and video.get("youtube_key")
                and all(encode[k] == video[k] for k in ("fps", "frame_count", "youtube_key")),
                "alternate encode does not match reference timeline")
    require(len(match["field_m"]) == 2 and all(number(x) > 0 for x in match["field_m"]),
            "invalid field dimensions")
    require(0 <= integer(clock["start_frame"]) < integer(clock["auto_end_frame"])
            <= integer(clock["teleop_frame"]) < integer(video["frame_count"])
            and number(clock["auto_s"]) > 0 and number(clock["teleop_s"]) > 0
            and clock["teleop_frame"] + clock["teleop_s"] * fps <= video["frame_count"],
            "invalid phase boundaries")


def verify_video(match, video):
    if video.get("fingerprint") is not None:
        approved = [match["video"], *match.get("aligned_encodes", [])]
        require(any(v["fingerprint"] == video["fingerprint"] for v in approved),
                "video fingerprint mismatch")
    for key in ("fps", "frame_count", "youtube_key"):
        if key in video and video[key] is not None and key in match["video"]:
            require(video[key] == match["video"][key], f"video {key} mismatch")


def clock_time(match, frame):
    """Return elapsed play time, excluding pre/post play and the transition."""
    v, c = match["video"], match["clock"]
    require(0 <= frame < v["frame_count"], "frame outside video")
    if c["start_frame"] <= frame < c["auto_end_frame"]:
        return c["auto_s"] * (frame - c["start_frame"]) / (c["auto_end_frame"] - c["start_frame"])
    elapsed = (frame - c["teleop_frame"]) / v["fps"]
    if 0 <= elapsed < c["teleop_s"]:
        return c["auto_s"] + elapsed
    return None


@dataclass(frozen=True)
class Point:
    frame: int
    t: float
    track: str
    team: int | None
    alliance: str
    x_m: float
    y_m: float
    source: str
    cameras: tuple[str, ...]
    detector_confidence: float | None
    identity_confidence: float | None
    source_t: float | None
    tracker_confidence: float | None


def point(match, frame, track, team, alliance, x, y, source, cameras=(),
          detector=None, identity=None, source_t=None, tracker=None):
    frame = integer(frame)
    t = clock_time(match, frame)
    if t is None:
        return None
    if team in (None, "") or isinstance(team, float) and math.isnan(team):
        team = None
    else:
        team = integer(team)
    require(alliance in ("red", "blue") and (team is None or team in match["alliances"][alliance]),
            f"team {team} not on {alliance} roster")
    require(track is not None and str(track), "missing track ID")
    def optional(value):
        if value in (None, "") or isinstance(value, float) and math.isnan(value):
            return None
        return number(value)
    return Point(frame, t, str(track), team, alliance, number(x), number(y), source,
                 tuple(cameras), optional(detector), optional(identity), optional(source_t),
                 optional(tracker))
