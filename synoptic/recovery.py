"""Reacquire lost robots from a synchronized Parallax run and audit crossings."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from . import adapters, corners, models
from .contract import Point, number, require

ANCHOR_S = 5.
CROSSING_M = 1.6
HANDOFF_M = 1.
HANDOFF_S = .5
MIN_READ = .98
MIN_QUALITY = .86

@dataclass(frozen=True)
class CorrectedPoint(Point):
    identity_evidence: dict

def corrected(p, track, team, decision, **support):
    """The original confidence described the old assignment, not the correction."""
    evidence = dict(support, decision=decision, frame=p.frame, source_track=p.track,
                    original=p.team, team=team)
    return CorrectedPoint(**dict(vars(p), track=track, team=team, identity_confidence=None,
                                 identity_evidence=evidence))


def read(path):
    return json.loads(path.read_bytes())


def source_points(directory, video, match, result, frames):
    """Reject stale replays, including a valid match on a different time grid."""
    from .__main__ import fingerprint
    from .crabbots import tracking_grid

    meta = read(directory / "result.json")
    expected = tracking_grid(frames, result["fps"], result["process_fps"], result["frame_count"])
    grid = meta["tracking_grid"]
    require(meta["match_key"] == match["match_key"] and meta["sha256"] == result["sha256"]
            and meta["status"] == "completed" and not meta["error"]
            and meta["revision"] == models.PARALLAX_REV and meta["models"] == models.PARALLAX
            and meta["settings"]["whole_match"] and meta["settings"]["robot_embedder"] == "s4"
            and grid == dict(expected, parallax_step=grid["parallax_step"])
            and grid["parallax_step"] > 0 and grid["parallax_step"] % grid["step"] == 0,
            "wrong Parallax recovery source")
    raw = read(directory / "match.json")
    source = raw["match"]["timeline"]["video"]
    fp = fingerprint(video)
    require(source["fingerprint"] == fp and source["fps"] in (grid["fps"], round(grid["fps"], 4))
            and source["frame_count"] == grid["frame_count"], "wrong recovery video")
    source["fps"] = grid["fps"]
    contract = dict(match, video=dict(match["video"], fingerprint=fp))
    paths = [p for p in adapters.parallax(contract, raw) if p and p.team is not None]
    require(paths and all((p.frame - grid["first"]) % grid["parallax_step"] == 0 for p in paths)
            and len({(p.frame, p.team) for p in paths}) == len(paths), "invalid recovery frames")
    return paths


def _near(a, b, fps, seconds):
    return (abs(a.frame - b.frame) <= seconds * fps and corners.same_period(a, b, fps))


def _teammate(a, b):
    return a.alliance == b.alliance and a.team != b.team


def _long_candidates(main, merged, secondary, frames, match, min_gap_s):
    """Only direct whole-match detections beyond the main anchor horizon."""
    fps = match["video"]["fps"]
    length, width = match["field_m"]
    _, history = corners.index_main(main)
    current, _ = corners.index_main(merged)
    frames = set(frames)
    for p in secondary:
        if (p.frame not in frames or p.team is None or p.source != "observed"
                or not p.cameras or not set(p.cameras) <= (corners.CORNERS | {"main"})
                or not .5 <= (p.detector_confidence or 0) <= 1
                or not (0 <= p.x_m <= length and 0 <= p.y_m <= width)):
            continue
        # The unbounded end of a phase is eligible, but never bridge a short bounded gap.
        _, near, reason = corners.gap_anchor(history[p.team], p, fps, min_gap_s)
        if reason == "short_gap" or any(_near(p, q, fps, ANCHOR_S) for q in near):
            continue
        rows = current[p.frame]
        old = [q for q in rows if q.team == p.team]
        if old and (len(old) != 1 or old[0].source not in ("held", "coasting", "interpolated")):
            continue
        if not old and sum(q.alliance == p.alliance for q in rows) >= 3:
            continue
        if any(q.team != p.team and corners._distance(p, q) < .7 for q in rows):
            continue
        yield p


def targets(main, merged, secondary, frames, match, min_gap_s):
    """Plan OCR without consulting its predictions. Keys are source frame and team."""
    fps = match["video"]["fps"]
    current, _ = corners.index_main(merged)
    jobs = {(p.frame, p.team): (p, "loss") for p in
            _long_candidates(main, merged, secondary, frames, match, min_gap_s)}
    # A competing Parallax ID on top of an existing teammate is a request
    # for new number evidence, never a reason to create a second robot.
    for p in secondary:
        if p.source != "observed" or not p.team or (p.detector_confidence or 0) < .5:
            continue
        for q in current[p.frame]:
            if (q.source == "observed" and q.team and _teammate(p, q)
                    and corners._distance(p, q) < .7):
                jobs[q.frame, q.team] = q, "dispute"
    recent = defaultdict(list)
    for p in sorted(merged, key=lambda a: a.frame):
        if p.source != "observed" or not p.team:
            continue
        key = p.frame, p.team
        if any(_teammate(p, q) and corners._distance(p, q) <= CROSSING_M for q in current[p.frame]):
            jobs[key] = p, "crossing"
        for view in corners.CORNERS.intersection(p.cameras):
            # A close crossing can switch a corner detection to another name
            # even if neither teammate has a direct main observation.
            recent[view] = [q for q in recent[view] if _near(p, q, fps, HANDOFF_S)]
            for q in recent[view]:
                if _teammate(p, q) and corners._distance(p, q) <= HANDOFF_M:
                    jobs[key] = p, "handoff"
                    jobs[q.frame, q.team] = q, "handoff"
            recent[view].append(p)
    return jobs


def verdict(readings, roster):
    """Abstain on weak or conflicting cameras. One frame contributes at most one vote."""
    winners = set()
    for r in readings:
        require(r["team"] in roster and 0 <= number(r["posterior"]) <= 1
                and 0 <= number(r["quality"]) <= 1, "invalid bumper evidence")
        if r["posterior"] >= MIN_READ and r["quality"] >= MIN_QUALITY:
            winners.add(r["team"])
    return next(iter(winners)) if len(winners) == 1 else None


def _segments(points, fps):
    segment = []
    for p in sorted(points, key=lambda p: p.frame):
        if segment:
            q = segment[-1]
            if (not _near(p, q, fps, .25) or
                    corners._distance(p, q) > .6 + 6 * (p.frame - q.frame) / fps):
                yield segment
                segment = []
        segment.append(p)
    if segment:
        yield segment


def reconcile(main, merged, jobs, evidence, match):
    """Conservatively patch estimates and corner claims. Preserve direct main geometry."""
    fps = match["video"]["fps"]
    base = {(p.frame, p.track): p for p in main}
    result = {(p.frame, p.track): p for p in merged}
    require(len(result) == len(merged), "duplicate source tracks")
    require(jobs.keys() == evidence.keys(), "incomplete recovery schedule")
    votes, groups, decisions = {}, defaultdict(list), {}
    for key, (p, reason) in jobs.items():
        reads = evidence[key]
        require(len({r["camera"] for r in reads}) == len(reads)
                and all(r["camera"] in p.cameras for r in reads), "wrong recheck camera")
        votes[key] = verdict(reads, match["alliances"][p.alliance])
        groups[reason == "loss", p.team, p.track].append(p)
    # Corroborate within one continuous path. Never carry evidence across
    # phases, track breaks, or a competing strong read.
    support, read_frames = {}, {}
    for group in groups.values():
        for seq in _segments(group, fps):
            for p in seq:
                neighbors = [q for q in seq if _near(p, q, fps, .65)]
                counts = Counter(votes[q.frame, q.team] for q in neighbors)
                counts.pop(None, None)
                if len(counts) == 1 and max(counts.values()) >= 2:
                    support[p.frame, p.team] = next(iter(counts))
                    read_frames[p.frame, p.team] = [q.frame for q in neighbors if votes[q.frame, q.team]]
    accepted = []
    for key, (p, reason) in jobs.items():
        confirmed = support.get(key)
        if reason == "loss":
            if confirmed == p.team:
                accepted.append(p)
            else:
                decisions[key] = "unconfirmed"
            continue
        if "main" in p.cameras:
            # A near-side bumper can belong to the neighboring robot.
            # Only swap names after *both* tracks repeatedly read the opposite number.
            other = p.frame, confirmed
            if (confirmed and confirmed != p.team and support.get(other) == p.team
                    and "main" in jobs[other][0].cameras and jobs[other][1] != "loss"):
                result[p.frame, p.track] = corrected(p, p.track, confirmed, "reciprocal_swap",
                    reads=read_frames[key], reciprocal_reads=read_frames[other])
                decisions[key] = "reciprocal_swap"
            else:
                decisions[key] = "review" if votes[key] not in (None, p.team) else "keep_main"
            continue
        if (votes[key] not in (None, p.team) or confirmed not in (None, p.team)
                or (reason == "handoff" and confirmed != p.team and votes[key] != p.team)):
            idx = p.frame, p.track
            if idx in base:
                require(base[idx].source != "observed", "cannot remove direct main data")
                result[idx] = base[idx]
            else:
                del result[idx]
            decisions[key] = "withhold_corner"
        else:
            decisions[key] = "keep_corner"

    current, _ = corners.index_main(result.values())
    pending, _ = corners.index_main(accepted)
    for p in accepted:
        peers = pending[p.frame]
        same = next((q for q in current[p.frame] if q.team == p.team), None)
        if (any(q.team != p.team and corners._distance(p, q) < .7
                for q in current[p.frame] + peers) or
                len({q.team for q in current[p.frame] + peers if q.alliance == p.alliance}) > 3
                or (not same and sum(q.alliance == p.alliance for q in current[p.frame]) +
                    sum(q.alliance == p.alliance and not any(o.team == q.team for o in current[p.frame])
                        for q in peers) > 3)):
            decisions[p.frame, p.team] = "collision"
            continue
        track = same.track if same else f"recovered:{p.team}"
        require(same is None or same.source != "observed", "cannot overwrite direct data")
        require(same or (p.frame, track) not in result, "recovery track collision")
        decisions[p.frame, p.team] = "replace_estimate" if same else "recover"
        key = p.frame, p.team
        result[p.frame, track] = corrected(p, track, p.team, decisions[key], reads=read_frames[key])
    paths = sorted(result.values(), key=lambda p: (p.frame, p.track))
    for frame in corners.index_main(paths)[0].values():
        teams = [p.team for p in frame if p.team]
        require(len(teams) == len(set(teams)) and all(n <= 3 for n in
                Counter(p.alliance for p in frame).values()), "duplicate recovery identity or slot")
    audit = [dict(frame=f, team=t, reason=jobs[f, t][1], read=votes[f, t],
                  corroborated=support.get((f, t)), decision=decisions[f, t])
             for f, t in sorted(jobs)]
    return paths, audit


def plan(out, match, main, merged, request, result, directory):
    import pyarrow.parquet as pq
    frames = sorted(set(pq.read_table(out / "tracks.parquet", columns=["frame"])["frame"].to_pylist()))
    video = Path(request["path"])
    secondary = source_points(directory, video, match, result, frames)
    return targets(main, merged, secondary, frames, match, request["min_gap_s"])


def inputs(out, directory):
    return dict(main=models.sha256(out / "result.json"), tracks=models.sha256(out / "tracks.parquet"),
                gaps=models.sha256(out / "gap_detections.json"), source=models.sha256(directory / "result.json"),
                export=models.sha256(directory / "match.json"))


def integrate(out, match, main, merged, request, result):
    import time
    start = time.monotonic()
    directory = out / "parallax"
    data = read(out / "rechecks.json")
    require(data["inputs"] == inputs(out, directory), "stale recovery evidence")
    jobs = plan(out, match, main, merged, request, result, directory)
    evidence = {(r["frame"], r["team"]): r["reads"] for r in data["rows"]}
    require(len(evidence) == len(data["rows"]), "duplicate recovery reads")
    appearance = {}
    if request.get("s4_crossings"):
        from . import crossings
        vectors = crossings.bank(out, data["appearance"], merged)
        paths, audit, windows = crossings.resolve(main, merged, jobs, evidence, match, vectors)
        (out / "crossings.json").write_text(json.dumps(dict(match_key=match["match_key"],
            appearance=data["appearance"], windows=windows), allow_nan=False))
        appearance["s4_crossings"] = dict(windows=len(windows), stages=data["stages"])
    else:
        paths, audit = reconcile(main, merged, jobs, evidence, match)
    original = {(p.frame, p.track): p for p in merged}
    final = {(p.frame, p.track): p for p in paths}
    changes = [dict(before=asdict(original[k]) if k in original else None,
                    after=asdict(final[k]) if k in final else None)
               for k in sorted(original.keys() | final.keys()) if original.get(k) != final.get(k)]
    counts = dict(Counter(r["decision"] for r in audit))
    (out / "recovery.json").write_text(json.dumps(dict(match_key=match["match_key"],
        sha256=result["sha256"], counts=counts, changes=changes, audit=audit), allow_nan=False))
    donor = read(directory / "result.json")
    cached = request.get("recovery_cached", False)
    cost = 0 if cached else donor.get("wall_seconds", donor["seconds"])
    return paths, dict(counts=counts, seconds=time.monotonic()-start + data["seconds"] + cost,
                       parallax_cached=cached, parallax_seconds=cost, metrics=data["metrics"], **appearance,
                       peak_allocated_bytes=max(data["peak_allocated_bytes"],
                                                0 if cached else donor["peak_allocated_bytes"]))
