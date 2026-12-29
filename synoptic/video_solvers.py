"""Cross-engine offline adapters. Load the independent checkouts only on workers."""

import math
import sys
from pathlib import Path
from statistics import median


def solve(version: int, samples: dict[int, list[dict]], fps: float,
          roster: dict) -> dict[int, list[dict]]:
    """Return source detections, never interpolated positions or solver-smoothed boxes."""
    if version not in (1, 2):
        raise ValueError("Expected solver version 1 or 2")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Expected positive source fps")
    teams = {side: list(map(int, roster.get(side, ()))) for side in ("red", "blue")}
    if any(len(t) != 3 for t in teams.values()) or len(set(teams["red"] + teams["blue"])) != 6:
        raise ValueError("Expected six distinct roster teams")
    engine = "crab" if version == 1 else "para"
    rows = {
        f: [dict(d, team=None, track=f"unknown/{f}/{i}")
            for i, d in enumerate(d for d in samples[f] if d["engine"] == engine)]
        for f in sorted(samples)
    }
    if not any(rows.values()):
        return rows
    root = Path("parallax" if version == 1 else "crab903736e").resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    if version == 1:
        _parallax(rows, fps, teams)
    else:
        _crabbots(rows, fps, teams, root)
    return rows


def _read(d, teams):
    read = d.get(d["engine"] + "_read")
    if read:
        team, confidence = read
        if team in teams and 0.5 < confidence <= 1:
            return team, confidence
    return None


def _parallax(rows, fps, teams):
    import numpy as np
    from web.field.hindsight import whole_match

    roster = {str(t): side for side, group in teams.items() for t in group}
    frames, trace, panels = [], [], {}
    keys, vectors = [], []
    for f, detections in rows.items():
        frames.append({"frame_num": f, "robots": []})
        fused = []
        for j, d in enumerate(detections):
            xy = [d["x"], d["y"]]
            fused.append({"pos": xy, "color": d["alliance"]})
            read = _read(d, teams.get(d["alliance"], teams["red"] + teams["blue"]))
            if read:
                team, confidence = read
                panels.setdefault(f, []).append({
                    "xy": xy, "view": d["camera"], "ref": j, "team": str(team),
                    "color": roster[str(team)], "confidence": confidence,
                    "exact": confidence >= 0.9,
                })
            if d["embedding"]:
                keys.append((f, j))
                vectors.append(d["embedding"])
        trace.append({"frame": f, "fused": fused, "det_to_slot": {}})
    summary = {"processing_ranges": [[min(rows), max(rows)]], "periods": [],
               "fps": fps, "output_center_push": {}}
    packed = {"keys": keys, "vectors": np.asarray(vectors, dtype=np.float32)} if keys else None
    result = whole_match.solve({"summary": summary, "frames": frames}, trace, roster,
                               fps, packed=packed, panels=panels)
    for frame in result["frames"]:
        for robot in frame["robots"]:
            if robot["state"] == "visible":
                j = int(robot["source"].removeprefix("fused/"))
                rows[frame["frame_num"]][j].update(team=int(robot["team_number"]),
                                                   track=robot["slot"])


def _crabbots(rows, fps, teams, root):
    import numpy as np
    from frctrack.config import load_config
    from frctrack.detection.infer import Detection
    from frctrack.identity.tracklets import TrackLog, solve_identities
    from frctrack.tracking.offline import Obs, plan_match

    cfg = load_config(root / "config.yaml")
    offline = cfg.tracking.offline
    frames = list(rows)
    times = [f / fps for f in frames]
    # Crabbots uses processed fps for duration penalties and frame-count thresholds.
    rate = fps / median(np.diff(frames)) if len(frames) > 1 else fps
    seen = {side: [[] for _ in frames] for side in teams}
    sources = {}
    for r, f in enumerate(frames):
        for d in rows[f]:
            side = d["alliance"]
            if side not in seen or d["score"] < offline.min_conf:
                continue
            det = Detection(np.asarray(d["box"]), d["score"], side, d["score"])
            look = np.asarray(d["embedding"], dtype=np.float32) if d["embedding"] else None
            obs = Obs(r, times[r], np.array([d["x"], d["y"]]), det, look)
            seen[side][r].append(obs)
            sources[id(obs)] = d
    plan = plan_match(seen, times, rate, offline)
    matched = np.zeros((len(frames), 6), dtype=bool)
    breaks = np.zeros_like(matched)
    positions = np.zeros((*matched.shape, 2))
    reads, looks = [], []
    for r, slots in enumerate(plan):
        if r:
            positions[r] = positions[r - 1]
        for slot, (obs, broke) in slots.items():
            matched[r, slot] = True
            breaks[r, slot] = broke
            positions[r, slot] = obs.z
            if obs.look is not None:
                looks.append((r, slot, obs.look))
            group = teams[obs.det.alliance]
            read = _read(sources[id(obs)], group)
            if read:
                team, confidence = read
                probs = np.full(3, (1 - confidence) / 2)
                probs[group.index(team)] = confidence
                reads.append((r, slot, probs, confidence))
    if not matched.any():
        return
    log = TrackLog(len(frames), np.maximum.accumulate(matched), matched, positions,
                   breaks, reads=reads)
    if looks:
        rr, slots, vectors = zip(*looks)
        log.looks = (np.asarray(rr), np.asarray(slots), np.stack(vectors))
    tracklets, indices, _, _, ids = solve_identities(log, cfg.identity, rate)
    for r, slots in enumerate(plan):
        for slot, (obs, _) in slots.items():
            k = int(ids[r, slot])
            j = int(indices[r, slot])
            d = sources[id(obs)]
            d["track"] = f"crab/{slot}/{k}"
            if k >= 0 and j >= 0:
                tl = tracklets[k]
                if tl.reads or tl.agreement >= cfg.identity.appearance_min_agree:
                    d["team"] = teams[obs.det.alliance][j]
