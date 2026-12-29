"""Fresh composite-video architecture benchmarks on the 2026 vision worker."""

import argparse
from bisect import bisect_left
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

from .architectures import predict
from .contract import require, validate, verify_video
from .evaluate import score
from .models import sha256
from .video_front import frames
from .video_reads import Reader


def validate_case(match):
    validate(match)
    require(all(None not in match["alliances"][side] for side in ("red", "blue")),
            "video comparison requires six roster teams")

def clips(match):
    fps, clock = match["video"]["fps"], match["clock"]
    for base, offset in [(clock["start_frame"], 3), (clock["teleop_frame"], 42),
                         (clock["teleop_frame"], 105)]:
        yield [round(base + fps * (offset + j/10)) for j in range(60)]


def reference(match, labels, indices):
    # Nearest annotated frame, including non-visible states in the lookup so
    # a hidden robot never inherits visibility from a more distant keyframe.
    refs, seen = {}, set()
    for path in labels:
        data = json.loads(path.read_bytes())
        team = int(data["team"])
        require(data["match_key"] == match["match_key"] and team not in seen and
                team in match["alliances"][data["alliance"]], "invalid reference team")
        seen.add(team)
        require(data["video"].get("fingerprint"), "missing reference fingerprint")
        verify_video(match, data["video"])
        times = [r["frame"] for r in data["keyframes"]]
        require(times == sorted(set(times)), "invalid annotation order")
        for f in indices:
            i = bisect_left(times, f)
            near = min(range(max(i-1, 0), min(i+1, len(times))),
                       key=lambda j: abs(times[j]-f), default=None)
            if near is None or abs(times[near]-f) > 2:
                continue
            row = data["keyframes"][near]
            if row["state"] == "visible" and row.get("field_xy"):
                x, y = row["field_xy"]
                refs.setdefault(f, []).append(SimpleNamespace(team=team, x_m=x, y_m=y))
    require(refs, "no visible references within two frames")
    return refs


def benchmark(match, samples, labels):
    validate_case(match)
    windows = list(clips(match))
    require(set(samples) == {f for frameset in windows for f in frameset},
            "missing or unexpected source frames")
    refs = reference(match, labels, samples)
    results = {}
    for version in range(1, 21):
        predictions = {}
        for indices in windows:
            observations = {f: samples[f] for f in indices}
            paths = predict(version, observations, match["video"]["fps"], match["alliances"])
            for f, rows in paths.items():
                counts = Counter(r["team"] for r in rows)
                predictions[f] = [SimpleNamespace(x_m=r["x"], y_m=r["y"],
                                  team=r["team"] if counts[r["team"]] == 1 else None,
                                  source=r.get("source", "observed")) for r in rows]
        measured = {f: [p for p in rows if p.source == "observed"]
                    for f, rows in predictions.items()}
        results[f"V{version}"] = {name: score(refs, bins, radius)
                                   for name, bins, radius in (("all", predictions, 1),
                                                              ("close", predictions, .5),
                                                              ("observed", measured, 1))}
    return results


def run(config, output):
    from .__main__ import fingerprint
    cfg = json.loads(config.read_bytes())
    match = cfg["match"]
    validate_case(match)
    require(not output.exists(), "output already exists")
    video = Path(cfg["video"])
    digest = sha256(video)
    require(fingerprint(video) in {v["fingerprint"] for v in [match["video"], *match.get("aligned_encodes", [])]}, "wrong input video")
    crab, para = Path(cfg["crab"]), Path(cfg["para"])
    for folder in (crab, para):
        result = json.loads((folder / "result.json").read_bytes())
        require(result["sha256"] == digest and result["match_key"] == match["match_key"],
                "calibration source mismatch")
    indices = [f for window in clips(match) for f in window]
    reader = Reader(match["alliances"])
    samples = {}
    for f, image, rows in frames(video, crab, para, indices):
        reader.enrich(image, rows)
        samples[f] = rows
    labels = list(map(Path, cfg["labels"]))
    results = benchmark(match, samples, labels)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(dict(match=match, video_sha256=digest, labels=list(map(sha256, labels)),
                       frames=indices, results=results), stream, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        run(args.config, args.output)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
