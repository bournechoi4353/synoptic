"""Offline color and spatial errors from frozen SFT development replays."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from math import hypot, isfinite
from pathlib import Path
from statistics import median
from types import SimpleNamespace


def diagnose(frames, rows, refs, roster, *, half_hits=None):
    """Match on position first. Alliance color never influences assignment."""
    from .evaluate import assign

    colors = {team: color for color, side in enumerate(("blue", "red")) for team in roster[side]}
    if len(colors) != 6 or None in colors or any(len(roster[s]) != 3 for s in ("blue", "red")):
        raise ValueError("expected two disjoint alliances")
    if len(frames) != len(rows) or frames != sorted(set(frames)):
        raise ValueError("invalid replay frame grid")
    bins = defaultdict(Counter)
    offsets = defaultdict(list)
    confusion = Counter()
    for frame, candidates in zip(frames, rows):
        if len(candidates) > 6 or any(c not in (0, 1) or not all(map(isfinite, (x, y, conf)))
                                     for x, y, c, conf in candidates):
            raise ValueError("invalid proposal")
        robots = refs.get(frame, [])
        if not robots:
            continue
        points = [SimpleNamespace(x_m=x, y_m=y, color=int(c)) for x, y, c, _ in candidates]
        bins["all"]["proposals"] += len(points)
        for radius in (.25, .5, 1.):
            pairs = dict(assign(robots, points, radius))
            if radius == .5 and half_hits is not None:
                half_hits.update((frame, j) for j in pairs)
            for j, robot in enumerate(robots):
                color = colors[robot.team]
                strata = ("all", ("blue", "red")[color],
                          "ends" if min(robot.x_m, 16.54-robot.x_m) < 3 else "middle",
                          "near" if robot.y_m < 4.035 else "far")
                if radius == 1:
                    for group in strata:
                        bins[group]["visible"] += 1
                if j not in pairs:
                    if radius == 1:
                        nearby = any(hypot(p.x_m-robot.x_m, p.y_m-robot.y_m) <= 1 for p in points)
                        for group in strata:
                            bins[group]["contested" if nearby else "no_candidate"] += 1
                    continue
                point = points[pairs[j]]
                for group in strata:
                    bins[group][f"matched_{radius}"] += 1
                    bins[group][f"correct_color_{radius}"] += int(point.color == color)
                    if radius == 1:
                        offsets[group].append((point.x_m-robot.x_m, point.y_m-robot.y_m))
                if radius == 1:
                    confusion[f"{color}->{point.color}"] += 1
    if not bins:
        raise ValueError("no visible references")
    for group, values in offsets.items():
        bins[group]["median_dx_m"], bins[group]["median_dy_m"] = map(median, zip(*values))
    return dict(groups=dict(bins), confusion_1m=dict(confusion))


def pool(matches, decoder):
    """Pool integer counts, not match percentages or medians of offsets."""
    totals = Counter()
    for match in matches.values():
        group = match[decoder]["groups"]["all"]
        totals.update({k: v for k, v in group.items() if not k.startswith("median_")})
    if (not totals["visible"] or totals["visible"] !=
            totals["matched_1.0"] + totals["contested"] + totals["no_candidate"]):
        raise ValueError("incomplete audit")
    recall = {k: totals[k] / totals["visible"]
              for radius in ("0.25", "0.5", "1.0")
              for k in (f"matched_{radius}", f"correct_color_{radius}")}
    return dict(counts=dict(totals), recall=recall)


def audit(root, checkpoint, replays, output, decoders=("radial_center", "maxima_roster"), ensemble=(),
          paired=False):
    from .contract import verify_video
    from .sft_registration import CURIE, PAIRS, check_split, evaluation_inputs, checkpoint_digests
    from .video_benchmark import reference

    if output.exists():
        raise FileExistsError(output)
    if not replays or not decoders or len(set(decoders)) != len(decoders):
        raise ValueError("need replays and unique decoders")
    if paired and len(decoders) != 2:
        raise ValueError("paired comparison requires two decoders in baseline, candidate order")
    comparisons = {}
    paths = [checkpoint, *ensemble]
    digests = checkpoint_digests(paths)
    mirror = None
    raw_crop = None
    phases = None
    matches = {}
    replay_sha256 = {}
    for path in replays:
        raw = path.read_bytes()
        replay = json.loads(raw)
        config = replay["config"]
        key = config["key"]
        if key not in (CURIE, *PAIRS) or key in matches:
            raise ValueError("invalid or duplicate development match")
        replay_sha256[key] = hashlib.sha256(raw).hexdigest()
        for model_path in paths:
            check_split(model_path, key)
        if not isinstance(replay.get("mirror", False), bool):
            raise ValueError("invalid mirror flag")
        if mirror is None:
            mirror = replay.get("mirror", False)
            raw_crop = replay.get("raw_crop", False)
            phases = replay.get("phases", False)
        if not isinstance(phases, bool) or phases is not replay.get("phases", False):
            raise ValueError("invalid or inconsistent phases")
        if not isinstance(raw_crop, bool) or raw_crop is not replay.get("raw_crop", False):
            raise ValueError("invalid or inconsistent crop mode")
        crab = root / "test1" if key == CURIE else root / "paired" / key / "crab"
        if (digests != [replay["checkpoint_sha256"], *replay.get("ensemble_sha256", [])]
                or mirror != replay.get("mirror", False)
                or config != json.loads((root / "vday" / key / "10.cfg").read_bytes())
                or hashlib.sha256((crab / "homography.json").read_bytes()).hexdigest()
                != replay["registration_sha256"]):
            raise ValueError("stale replay inputs")
        match, labels = evaluation_inputs(root, config, json.loads((crab / "result.json").read_bytes()))
        if match["match_key"] != key or match["alliances"] != config["roster"]:
            raise ValueError("unexpected match or roster")
        verify_video(match, dict(fingerprint=config["video"], fps=config["fps"]))
        frames = sum(config["index"], [])
        refs = reference(match, sorted(labels.glob("*.json")), frames)
        matches[key] = {}
        hits = []
        for decoder in decoders:
            matched = set() if paired else None
            report = diagnose(frames, replay["predictions"][decoder], refs, config["roster"],
                              half_hits=matched)
            hits.append(matched)
            totals = report["groups"]["all"]
            original = replay["counts"][decoder]
            if "0.25" in original and original["0.25"] != totals.get("matched_0.25", 0):
                raise ValueError("replay counts changed")
            if any(original[k] != totals[v] for k, v in (
                    ("visible", "visible"), ("proposals", "proposals"),
                    ("0.5", "matched_0.5"), ("1.0", "matched_1.0"))):
                raise ValueError("replay counts changed")
            matches[key][decoder] = report
        if paired:
            baseline, candidate = hits
            comparisons[key] = dict(gained=len(candidate - baseline), lost=len(baseline - candidate),
                                    both=len(baseline & candidate),
                                    neither=totals["visible"] - len(baseline | candidate))
    result = dict(checkpoint_sha256=digests[0], ensemble_sha256=digests[1:], mirror=mirror,
                  raw_crop=raw_crop, phases=phases, replay_sha256=replay_sha256, matches=matches,
                  pooled={d: pool(matches, d) for d in decoders})
    if paired:
        result["paired_0.5"] = dict(baseline=decoders[0], candidate=decoders[1], matches=comparisons,
                                    pooled={k: sum(c[k] for c in comparisons.values())
                                            for k in ("gained", "lost", "both", "neither")})
    with output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("replays", type=Path, nargs="+")
    parser.add_argument("--decoders", nargs="+", default=["radial_center", "maxima_roster"])
    parser.add_argument("--paired", action="store_true", help="count 0.5 m gains and losses vs first decoder")
    parser.add_argument("--ensemble", type=Path, nargs="+", default=())
    print(json.dumps(audit(**vars(parser.parse_args()))))
