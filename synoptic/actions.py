"""2026 action evidence from published 10 Hz fused paths.

An optional machine tracker can publish pieces.json beside paths.json:
{ "version": 1, "match_key": "...", "observations": [
  {"piece":"global track ID", "tick":42, "view":"video digest", "frame":120,
   "source":"observed", "confidence":0.95, "state":"carried", "x_m":2, "y_m":3}
] }
One fused observation per piece/tick. States are detector evidence of carriage,
free flight or hub entry ("carried", "flight", "hub"), not inferred from
proximity or score changes. No team labels are consumed from this stream.
"""

from collections import Counter, defaultdict
from copy import deepcopy
import json
from math import hypot

from .contract import number, require
from .strategy import movement
from .worker import ARTIFACT_ERRORS


def distance(a, b):
    return hypot(a["x_m"] - b["x_m"], a["y_m"] - b["y_m"])


def runs(points, auto, limit):
    """Continuous measured segments; the auto/teleop transition is not play."""
    segment = []
    for tick in sorted(points):
        if segment and (tick != segment[-1]+1 or tick == auto or
                        distance(points[tick], points[segment[-1]]) > limit):
            yield segment
            segment = []
        segment.append(tick)
    if segment:
        yield segment


def motion(card, track, opponents, auto, end, middle):
    actions = card["actions"]
    for phase, start, stop in (("auto", 0, auto), ("endgame", end-300, end)):
        stats = movement(track, start, stop)
        card["coverage"][phase] = stats
        card["metrics"][phase+"_m"] = stats["measured_m"]
        phase_points = {t: p for t, p in track.items() if start <= t < stop}
        for ticks in runs(phase_points, auto, .9):
            meters = sum(distance(track[a], track[b]) for a, b in zip(ticks, ticks[1:]))
            if meters >= .5:
                actions.append(dict(kind=phase+"_motion", start_tick=ticks[0], tick=ticks[-1],
                                    measured_m=round(meters, 2)))
    for segment in runs(track, auto, .9):
        start, stop = segment[0], segment[-1]+1
        crossings = movement(track, start, stop, middle)["crossings"] or []
        for a, b in zip(crossings[::2], crossings[1::2]):
            actions.append(dict(kind="cycle", start_tick=a["start_tick"], tick=b["tick"],
                                crossings=[a, b]))
        for opponent, other in opponents:
            near = {t: other[t] for t in segment if t in other and distance(track[t], other[t]) <= 1.5}
            for contact in runs(near, auto, .9):
                if len(contact) >= 5:
                    actions.append(dict(kind="opponent_proximity", opponent=opponent,
                                        start_tick=contact[0], tick=contact[-1]))


def piece_tracks(data, frames, key):
    require(data["version"] == 1 and data["match_key"] == key
            and isinstance(data["observations"], list), "wrong piece stream")
    tracks = defaultdict(dict)
    seen = set()
    for p in data["observations"]:
        piece, tick = p["piece"], p["tick"]
        require(isinstance(piece, str) and piece and type(tick) is int, "invalid piece key")
        if (piece, tick) in seen:
            tracks[piece].pop(tick, None)
            continue
        seen.add((piece, tick))
        robots = frames.get(tick, [])
        confidence = number(p["confidence"])
        if (type(p["frame"]) is not int or p["source"] != "observed" or not .8 <= confidence <= 1 or
                p["state"] not in ("carried", "flight", "hub")):
            continue
        def aligned(robot):
            return any(s["view"] == p["view"] and s["frame"] == p["frame"]
                       for s in robot["evidence"])
        if not any(map(aligned, robots)):
            continue
        sample = dict(p, x_m=number(p["x_m"]), y_m=number(p["y_m"]),
                      confidence=confidence, owner=None)
        if p["state"] == "carried":
            near = [r for r in robots if distance(r, sample) <= .8]
            if len(near) != 1 or near[0]["team"] is None or not aligned(near[0]):
                continue
            sample["owner"] = near[0]["team"]
            sample["carrier"] = near[0]
        tracks[piece][tick] = sample
    return tracks


def infer_piece(cards, piece, points, segment):
    """Require sustained control on each side of a pass, with no missing bins."""
    i = 0
    while i < len(segment):
        start = segment[i]
        owner = points[start]["owner"]
        i += 1
        if owner is None:
            continue
        while (i < len(segment) and points[segment[i]]["owner"] == owner and
               distance(points[segment[i-1]]["carrier"], points[segment[i]]["carrier"]) <= .9):
            i += 1
        last = segment[i-1]
        if last-start < 2:
            continue
        def record(kind, stop, **extra):
            confidence = min(points[t]["confidence"] for t in range(start, stop+1))
            cards[str(owner)]["actions"].append(dict(kind=kind, piece=piece, start_tick=start,
                                                      tick=stop, min_confidence=confidence, **extra))
        record("possession", last)
        while i < len(segment) and points[segment[i]]["state"] == "flight":
            i += 1
        if i == len(segment) or segment[i]-last < 3:
            continue
        arrival = segment[i]
        target = points[arrival]
        if distance(points[last], target) < 1.5:
            continue
        if target["state"] == "hub":
            record("shot", arrival, release_tick=last)
        else:
            receiver = target["owner"]
            if (receiver != owner and cards[str(receiver)]["alliance"] == cards[str(owner)]["alliance"]
                    and i+2 < len(segment) and
                    all(points[t]["owner"] == receiver for t in segment[i:i+3]) and
                    all(distance(points[t]["carrier"], points[t+1]["carrier"]) <= .9
                        for t in (arrival, arrival+1))):
                record("pass", arrival+2, release_tick=last, receiver=receiver)


def analyze(root, report):
    path = (root / report["replay"]).with_name("paths.json")
    data = json.loads(path.read_bytes())
    key = report["match_key"]
    require(data["match_key"] == key, "wrong match")
    view = next(iter(data["views"].values()))
    clock = view["clock"]
    auto = round(number(clock["auto_s"])*10)
    end = auto + round(number(clock["teleop_s"])*10)
    require(auto > 0 and end-auto >= 300, "invalid clock")
    middle = number(view["field_m"][0])/2
    cards = report["teams"]
    tracks = defaultdict(dict)
    frames = {}
    for frame in data["frames"]:
        tick = frame["tick"]
        require(type(tick) is int and 0 <= tick < end and tick not in frames, "invalid tick")
        frames[tick] = []
        for robot in frame["robots"]:
            if robot.get("source", "observed") != "observed" or not robot.get("evidence"):
                continue
            team = robot["team"]
            point = dict(robot, x_m=number(robot["x_m"]), y_m=number(robot["y_m"]))
            frames[tick].append(point)
            if team is not None:
                require(type(team) is int and cards[str(team)]["alliance"] == robot["alliance"]
                        and tick not in tracks[team], "invalid identity")
                tracks[team][tick] = point

    for view in data["views"]:
        launches = path.with_name(f"launches-{view}.json")
        try:
            record = json.loads(launches.read_bytes())
            require(record["version"] == 1 and record["match_key"] == key and record["view"] == view,
                    "unrelated launches")
            pending = []
            for sample in record["samples"]:
                team, tick = sample["team"], sample["tick"]
                require(sample["kind"] in ("passing", "shooting") and number(sample["detector_score"]) > 0
                        and any(r["view"] == view and r["frame"] == sample["frame"]
                                for r in tracks[team][tick]["evidence"]), "unmatched launch")
                pending.append((cards[str(team)], dict(kind=sample["kind"]+"_candidate",
                                tick=tick, start_tick=tick, frame=sample["frame"], view=view,
                                detector_score=number(sample["detector_score"]))))
            for card, event in pending:
                card["actions"].append(event)
            report.setdefault("launch_evidence", []).append(launches.relative_to(root).as_posix())
        except FileNotFoundError:
            continue
        except ARTIFACT_ERRORS:
            report["launch_error"] = "Invalid launch observations"

    pieces = path.with_name("pieces.json")
    try:
        observations = piece_tracks(json.loads(pieces.read_bytes()), frames, key)
    except FileNotFoundError:
        report["piece_status"] = "missing"
    except ARTIFACT_ERRORS:
        report["piece_status"] = "invalid"
    else:
        report["pieces"] = pieces.relative_to(root).as_posix()
        report["piece_status"] = "observed" if any(observations.values()) else "no usable observations"
        for piece, points in observations.items():
            for segment in runs(points, auto, 3):
                infer_piece(cards, piece, points, segment)
        piece_ticks = {t for points in observations.values() for t in points}
        for team, card in cards.items():
            card["coverage"]["piece_samples"] = len(piece_ticks.intersection(tracks[int(team)]))

    for team, card in cards.items():
        track = tracks[int(team)]
        card["coverage"].update(samples=len(track), expected=end)
        opponents = [(int(t), tracks[int(t)]) for t, c in cards.items()
                     if c["alliance"] != card["alliance"]]
        motion(card, track, opponents, auto, end, middle)
        card["actions"].sort(key=lambda a: a["start_tick"])
        counts = Counter(a["kind"] for a in card["actions"])
        card["metrics"].update(shots=counts.get("shot"), passes=counts.get("pass"),
                               possessions=counts.get("possession"), cycles=counts.get("cycle"),
                               opponent_proximity=counts.get("opponent_proximity"))


def build(root, state):
    matches = []
    for match in state["matches"]:
        teams = {str(t): dict(alliance=color, coverage=dict(samples=None, expected=None,
                                                           piece_samples=None), actions=[],
                              metrics=dict(auto_m=None, endgame_m=None, shots=None, passes=None,
                                           cycles=None, possessions=None, opponent_proximity=None))
                 for color, roster in match["alliances"].items() for t in roster if t is not None}
        report = dict(match_key=match["match_key"], replay=match.get("report"), pieces=None,
                      cached=bool(match.get("cached")), teams=teams, official_scores=match["scores"],
                      piece_status="unavailable")
        matches.append(report)
        if not report["replay"] or not report["match_key"].startswith("2026"):
            report["error"] = match.get("report_error") or "No supported replay"
            continue
        try:
            candidate = deepcopy(report)
            analyze(root, candidate)
            report.update(candidate)
        except ARTIFACT_ERRORS:
            report["error"] = "Invalid replay evidence"
    return dict(version=1, event=state["event_key"], matches=matches,
                method="Partial observations, not totals. Replay#tick at 10 Hz links paths.json; "
                       "piece ID and inclusive ticks index pieces.json. Named fused positions only. "
                       "Motion sums adjacent steps <=0.9 m; examples require >=0.5 m continuous "
                       "travel. Endgame is final 30 s. Cycles are "
                       "center-line round trips across a ±0.75 m band. Opponent proximity "
                       "within 1.5 m for 5+ ticks is not defense. Piece samples count overlapping "
                       "robot and piece bins. Possession requires unique carriage within 0.8 m "
                       "for 3+ ticks. Pass to teammate or shot to hub requires 2+ flight bins "
                       "and >=1.5 m displacement. Minimum detector confidence 0.8, not attribution "
                       "probability. Launch candidates are Parallax samples corroborated by "
                       "same-frame robot locations, not attempts, completions or scores. "
                       "Official totals remain alliance-only; no points inferred.")
