"""Sequence-level S4 matching for teammate encounters, with optional digit support."""
from collections import Counter, defaultdict
from itertools import groupby
from statistics import mean
import time

from . import cascade, corners, models, recovery
from .contract import require

CONTEXT_S = 1.
MAX_BREAK_S = .5
MIN_SIM = .70
MIN_MARGIN = .09


def key(p):
    return p.frame, p.team


def observed(points):
    return {key(p): p for p in points if p.team and p.source == "observed"}


def boxes(out, points):
    """Use the detector's original source-frame box for each measured point."""
    import pyarrow.parquet as pq

    cols = ["frame", "track_id", "box_x1", "box_y1", "box_x2", "box_y2"]
    main = {(r["frame"], str(r["track_id"])): [r[k] for k in cols[2:]]
            for r in pq.read_table(out / "tracks.parquet", columns=cols).to_pylist()}
    side = {}
    for row in recovery.read(out / "gap_detections.json")["calls"]:
        for detection, xyxy in zip(row["detections"], row["boxes"], strict=True):
            side[row["frame"], row["camera"], *detection] = xyxy
    for k, p in sorted(points.items()):
        camera, = p.cameras
        if camera == "main":
            box = main[p.frame, p.track]
        else:
            box = side[p.frame, camera, p.alliance, p.x_m, p.y_m, p.detector_confidence]
        yield k, box


def extract(video, out, merged, px, stats):
    """Build one replayable S4 feature bank for both clean references and encounters."""
    import cv2
    import numpy as np
    from unittest.mock import patch
    from web.students import s4_embedder as s4

    start = time.monotonic()
    models.verify(px, {cascade.S4: models.PARALLAX[cascade.S4]})
    with patch.object(s4, "BACKBONE", s4.BACKBONE.removeprefix("timm/")):
        model = s4.S4Embedder(px / cascade.S4, device="cuda")
    loaded = time.monotonic()
    keys, vectors, crops = [], [], []

    def flush():
        if crops:
            t = time.monotonic()
            features = model.embed_crops(crops)
            stats.s4_seconds += time.monotonic() - t
            stats.embeddings += len(crops)
            vectors.extend(features)
            crops.clear()

    cap = cv2.VideoCapture(str(video))
    pos = -1
    try:
        for k, box in boxes(out, observed(merged)):
            if None in box or not np.isfinite(box).all():
                continue
            if pos != k[0]:
                while pos < k[0]:
                    require(cap.grab(), "missing S4 frame")
                    pos += 1
                ok, frame = cap.retrieve()
                require(ok, "S4 frame decode failed")
            crop = s4.robot_crop(frame, box)
            if crop is not None:
                crops.append(crop.copy())
                keys.append(k)
                if len(crops) == 64:
                    flush()
        flush()
    finally:
        cap.release()
    path = out / "crossings.npz"
    np.savez(path, keys=np.asarray(keys, dtype=np.int64).reshape(-1, 2),
             vectors=np.asarray(vectors, dtype=np.float32).reshape(-1, s4.EMB_DIM))
    meta = dict(sha256=models.sha256(path), model=models.PARALLAX[cascade.S4], count=len(keys))
    return meta, dict(s4_load=loaded-start, s4_inference=stats.s4_seconds,
                      s4_decode_save=time.monotonic()-loaded-stats.s4_seconds)


def bank(out, data, merged):
    import numpy as np

    path = out / "crossings.npz"
    require(data["sha256"] == models.sha256(path) and data["model"] == models.PARALLAX[cascade.S4],
            "stale S4 appearance data")
    with np.load(path, allow_pickle=False) as saved:
        keys, vectors = saved["keys"], saved["vectors"]
    n = data["count"]
    require(keys.dtype.kind == "i" and keys.shape == (n, 2) and vectors.shape == (n, 128),
            "wrong S4 feature dimensions")
    keys = list(map(tuple, keys.tolist()))
    norms = np.linalg.norm(vectors, axis=1)
    require(len(set(keys)) == n and set(keys) <= observed(merged).keys()
            and np.isfinite(norms).all() and (norms > 0).all(), "invalid S4 features")
    return dict(zip(keys, vectors / norms[:, None]))


def episodes(jobs, points, fps):
    """Merge overlapping context windows, independently per alliance and phase."""
    seeds = defaultdict(list)
    for p, reason in jobs.values():
        if reason != "loss":
            seeds[p.alliance].append(p)
    for color, triggers in sorted(seeds.items()):
        windows = []
        for p in sorted(triggers, key=key):
            if not windows or not recovery._near(p, windows[-1][-1], fps, 2 * CONTEXT_S):
                windows.append([])
            windows[-1].append(p)
        for window in windows:
            first, last = window[0], window[-1]
            members = [p for p in points.values() if p.alliance == color
                       and first.frame - fps * CONTEXT_S <= p.frame <= last.frame + fps * CONTEXT_S
                       and corners.same_period(p, first, fps)]
            yield first.frame, last.frame, sorted(members, key=key)


def _paths(members, vectors, fps):
    """Join detections without using their assigned names. Split ambiguous links."""
    lanes = []
    for _, rows in groupby(members, key=lambda p: p.frame):
        incoming = list(rows)
        edges = defaultdict(list)
        for i, p in enumerate(incoming):
            if key(p) not in vectors:
                continue
            for j, lane in enumerate(lanes):
                q = lane[-1]
                if p.cameras != q.cameras or not recovery._near(p, q, fps, MAX_BREAK_S):
                    continue
                d = corners._distance(p, q)
                limit = .45 + 5 * (p.frame - q.frame) / fps
                if d > limit:
                    continue
                sim = mean(float(vectors[key(p)] @ vectors[key(x)]) for x in lane[-3:])
                if sim < (.60 if p.frame-q.frame <= .2*fps else MIN_SIM):
                    continue
                score = sim - .18*d/limit - .16*(p.frame-q.frame)/fps
                edges["new", i].append((score, j))
                edges["old", j].append((score, i))

        def best(side, index):
            choices = sorted(edges[side, index], reverse=True)
            if choices and (len(choices) == 1 or choices[0][0] - choices[1][0] >= .04):
                return choices[0][1]

        for i, p in enumerate(incoming):
            if key(p) not in vectors:
                continue
            j = best("new", i)
            if j is not None and best("old", j) == i:
                lanes[j].append(p)
            else:
                lanes.append([p])
    return lanes


def _references(merged, jobs, vectors, fps):
    """Collect spaced, isolated exemplars. Keep each camera and phase independent."""
    frames, _ = corners.index_main(merged)
    references = defaultdict(list)
    for p in sorted(observed(merged).values(), key=key):
        if (key(p) in jobs or key(p) not in vectors or (p.identity_confidence or 0) < .9
                or (p.detector_confidence or 0) < .55
                or any(recovery._teammate(p, q) and corners._distance(p, q) <= 1.8
                       for q in frames[p.frame])):
            continue
        bucket = references[p.cameras, p.team]
        if not bucket or p.frame - bucket[-1].frame >= .25 * fps:
            bucket.append(p)
    return references


def _score(lane, roster, references, vectors, votes, fps):
    """Pool similarities over the whole connected path. No self-matches."""
    import numpy as np

    gallery = {}
    x = np.stack([vectors[key(p)] for p in lane])
    head, tail = lane[0], lane[-1]
    for team in roster:
        refs = [vectors[key(q)] for q in references[head.cameras, team]
                if corners.same_period(q, head, fps)
                and (q.frame < head.frame - fps*.25 or q.frame > tail.frame + fps*.25)]
        if len(refs) >= 2:
            values = x @ np.stack(refs).T
            gallery[team] = np.partition(values, -2, axis=1)[:, -2:].mean(axis=1)
    names = Counter(p.team for p in lane)
    support = Counter(votes.get(key(p)) for p in lane)
    support.pop(None, None)
    scores = {t: float(values.mean()) for t, values in gallery.items()}
    ranked = {team: score + min(.06, .02*support[team]) for team, score in scores.items()}
    winner = max(ranked, key=ranked.get, default=None)
    margin = (ranked[winner] - max([v for t, v in ranked.items() if t != winner] + [.55])
              if winner is not None else 0.)
    confident = (len(lane) >= 3 and winner is not None and scores[winner] >= MIN_SIM
                 and margin >= MIN_MARGIN and not (set(support) - {winner}))
    summary = dict(camera=head.cameras[0], first=head.frame, last=tail.frame, frames=len(lane),
                   original=dict(names), similarity=scores, bumper_votes=dict(support),
                   winner=winner, margin=margin, confirmed=confident)
    supported = {}
    summary["corrections"] = []
    if confident:
        for label, group in groupby(enumerate(lane), key=lambda item: item[1].team):
            rows = list(group)
            if label != winner:
                # Test the proposed correction itself, even if the rest of
                # the sequence is long and well identified.
                idx = [i for i, _ in rows]
                score = float(gallery[winner][idx].mean())
                if len(rows) < 3 or score < MIN_SIM:
                    continue
                if label in gallery:
                    if score - float(gallery[label][idx].mean()) < MIN_MARGIN:
                        continue
                elif names[winner] < 3:
                    continue
                summary["corrections"].append(dict(
                    original=label, frames=[p.frame for _, p in rows], similarity=score,
                    previous_similarity=float(gallery[label][idx].mean()) if label in gallery else None,
                    anchor_frames=[q.frame for q in lane if q.team == winner] if label not in gallery else [],
                    lane_margin=margin))
            for _, p in rows:
                supported[key(p)] = winner
    return supported, summary


def resolve(main, merged, jobs, evidence, match, vectors):
    """Change names only on coherent sequences. Retain the original loss rules."""
    fps = match["video"]["fps"]
    points = observed(merged)
    require(jobs.keys() == evidence.keys(), "incomplete recovery schedule")
    loss = {k: v for k, v in jobs.items() if v[1] == "loss"}
    current, audit = recovery.reconcile(main, merged, loss, {k: evidence[k] for k in loss}, match)
    votes = {}
    for k, (p, reason) in jobs.items():
        if reason != "loss":
            require(points.get(k) == p and len(evidence[k]) <= 1
                    and all(r["camera"] in p.cameras for r in evidence[k]), "wrong crossing evidence")
            votes[k] = recovery.verdict(evidence[k], match["alliances"][p.alliance])
    references = _references(merged, jobs, vectors, fps)
    windows, claims, support = [], {}, {}
    for start, end, members in episodes(jobs, points, fps):
        color = members[0].alliance
        lanes = []
        for lane in _paths(members, vectors, fps):
            if not any(key(p) in votes for p in lane):
                continue
            supported, summary = _score(lane, match["alliances"][color], references, vectors, votes, fps)
            summary["keys"] = [key(p) for p in lane]
            lanes.append(summary)
            claims.update(supported)
            for correction in summary["corrections"]:
                for frame in correction["frames"]:
                    support[frame, correction["original"]] = correction
        windows.append(dict(first=start, last=end, alliance=color, lanes=lanes))

    base = {(p.frame, p.track): p for p in main}
    output = {(p.frame, p.track): p for p in current}
    by_frame, history = corners.index_main(current)
    proposals = Counter((f, t) for (f, old), t in claims.items() if old != t)
    for k in sorted(votes.keys() | {k for k, t in claims.items() if t != k[1]}):
        p = points[k]
        f, team = k
        winner = claims.get(k)
        reason = jobs[k][1] if k in jobs else "sequence"
        decision = "keep_main" if "main" in p.cameras else "keep_corner"
        index = p.frame, p.track
        if winner and winner != team and proposals[f, winner] == 1:
            other = next((q for q in by_frame[f] if q.team == winner), None)
            if (other and other.source == "observed" and claims.get(key(other)) == team
                    and proposals[f, team] == 1 and other.cameras == p.cameras):
                output[index] = recovery.corrected(p, p.track, winner, "sequence_swap", **support[k])
                decision = "sequence_swap"
            elif ("main" not in p.cameras and other and other.source in
                  ("held", "interpolated", "coasting") and all(
                    corners._distance(p, q) <= .6 + 6*abs(f-q.frame)/fps
                    for q in history[winner] if recovery._near(p, q, fps, .5))):
                # Restore the old estimate, then apply the measured box to the
                # correct empty slot. Never displace a measured teammate.
                output[f, other.track] = recovery.corrected(p, other.track, winner, "sequence_reassign",
                                                            **support[k])
                decision = "sequence_reassign"
        if decision.startswith("keep") and (votes.get(k) not in (None, team)
                or winner not in (None, team) or
                (reason == "handoff" and winner != team and votes.get(k) != team)):
            decision = "review" if "main" in p.cameras else "withhold_corner"
        if decision in ("withhold_corner", "sequence_reassign"):
            if index in base:
                require(base[index].source != "observed", "cannot remove main data")
                output[index] = base[index]
            else:
                del output[index]
        audit.append(dict(frame=f, team=team, reason=reason, read=votes.get(k),
                          corroborated=winner, decision=decision))
    paths = sorted(output.values(), key=lambda p: (p.frame, p.track))
    for rows in corners.index_main(paths)[0].values():
        teams = [p.team for p in rows if p.team]
        require(len(set(teams)) == len(teams) and all(n <= 3 for n in
                Counter(p.alliance for p in rows).values()), "duplicate S4 identity or slot")
    return paths, sorted(audit, key=lambda r: (r["frame"], r["team"])), windows
