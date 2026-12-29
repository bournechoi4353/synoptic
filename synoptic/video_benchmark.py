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


def phase_frames(match, rate):
    clock, fps = match["clock"], match["video"]["fps"]
    require(rate in (10, 20, 30, 60) and rate <= round(fps), "unsupported phase rate")
    for start, duration, end in (("start_frame", "auto_s", clock["auto_end_frame"]),
                                 ("teleop_frame", "teleop_s", match["video"]["frame_count"])):
        yield [f for j in range(round(clock[duration] * rate))
               if (f := clock[start] + round(j * fps / rate)) < end]

def compare_v1(match, samples, labels, windows, rate):
    from .v1_trials import trials
    require(set(samples) == {f for w in windows for f in w}, "missing or unexpected source frames")
    grid = [f for w in windows for f in w[::rate//10]]
    refs = reference(match, labels, grid)
    predictions = {}
    for window in windows:
        for version, paths in trials({f: samples[f] for f in window},
                                     match["video"]["fps"], match["alliances"]):
            bins = predictions.setdefault(version, {})
            for f, rows in paths.items():
                if f not in refs:
                    continue
                counts = Counter(d["team"] for d in rows)
                bins[f] = [SimpleNamespace(x_m=d["x"], y_m=d["y"],
                           team=d["team"] if counts[d["team"]] == 1 else None,
                           source=d.get("source", "observed")) for d in rows]
    results = {}
    for version, bins in predictions.items():
        observed = {f: [p for p in rows if p.source == "observed"] for f, rows in bins.items()}
        results[version] = dict(all=score(refs, bins, 1), close=score(refs, bins, .5),
                                observed=score(refs, observed, 1))
    return results

def score_crabbots(match, tracks, labels, indices):
    """Score a native Crabbots run without re-solving or interpolating tracks."""
    from .adapters import crabbots
    refs = reference(match, labels, indices)
    frames_by_id = {}
    for point in crabbots(match, tracks):
        if point is not None:
            frames_by_id.setdefault(point.frame, []).append(point)
    require(frames_by_id, "no usable Crabbots tracks")
    # The native 30 Hz output can fall between 10 Hz reference ticks at 60 fps.
    # Select a whole frame, never a different timestamp for each robot.
    bins = {f: next((frames_by_id[i] for i in (f, f-1, f+1) if i in frames_by_id), [])
            for f in refs}
    measured = {f: [p for p in rows if p.source == "observed"] for f, rows in bins.items()}
    return dict(all=score(refs, bins, 1), close=score(refs, bins, .5),
                observed=score(refs, measured, 1))

def run(config, output, *, v1=None, rate=10, crabbots_only=False):
    from .__main__ import fingerprint
    cfg = json.loads(config.read_bytes())
    match = cfg["match"]
    validate_case(match)
    require(not output.exists(), "output already exists")
    video = Path(cfg["video"])
    digest = sha256(video)
    require(fingerprint(video) in {v["fingerprint"] for v in [match["video"], *match.get("aligned_encodes", [])]}, "wrong input video")
    crab = Path(cfg["crab"])
    for folder in ([crab] if crabbots_only else [crab, Path(cfg["para"])]):
        result = json.loads((folder / "result.json").read_bytes())
        require(result["sha256"] == digest and result["match_key"] == match["match_key"],
                "calibration source mismatch")
    require(v1 in (None, "clips", "full"), "invalid V1 mode")
    require(v1 == "full" or rate == 10, "rate requires full V1 mode")
    require(not (crabbots_only and v1), "choose one benchmark")
    windows = list(phase_frames(match, rate) if v1 == "full" or crabbots_only else clips(match))
    indices = [f for window in windows for f in window]
    labels = list(map(Path, cfg["labels"]))
    if crabbots_only:
        tracks = crab / "tracks.csv"
        # Older exports omit these fields. Do not label a known fast run as standard.
        require(result.get("detector_tta") is not False, "V21 requires standard Crabbots mode")
        metadata = dict(rate=rate, tracks_sha256=sha256(tracks), crabbots_revision=result["revision"],
                        process_fps=result.get("process_fps"), detector_tta=result.get("detector_tta"),
                        result_sha256=sha256(crab / "result.json"))
        results = {"V21": score_crabbots(match, tracks, labels, indices)}
    else:
        reader = Reader(match["alliances"])
        samples = {}
        for f, image, rows in frames(video, crab, Path(cfg["para"]), indices):
            reader.enrich(image, rows)
            samples[f] = rows
        results = (compare_v1(match, samples, labels, windows, rate) if v1
                   else benchmark(match, samples, labels))
        metadata = dict(v1=v1, rate=rate) if v1 else {}
    with output.open("x", encoding="utf-8") as stream:
        json.dump(dict(match=match, video_sha256=digest, labels=list(map(sha256, labels)),
                       frames=indices, results=results, **metadata), stream, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--v1", choices=("clips", "full"))
    mode.add_argument("--crabbots", action="store_true", help="score native full-match Crabbots tracks")
    parser.add_argument("--rate", type=int, default=10)
    args = parser.parse_args()
    try:
        run(args.config, args.output, v1=args.v1, rate=args.rate, crabbots_only=args.crabbots)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
