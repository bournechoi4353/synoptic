"""Run the Parallax robot detector only on eligible Synoptic gaps."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import uuid

from . import cascade, corners, models
from .contract import clock_time, number, require
from .crabbots import tracking_grid
from .fusion import load_main

CORNER_MODEL = "runs/train/det_v5_rtdetrl_1024/weights/best.pt"


def targets(match, main, frames, min_gap_s=.5):
    """Predict search locations from main observations and estimates alone."""
    min_gap_s = number(min_gap_s)
    require(min_gap_s >= .5, "minimum gap must be at least 0.5 s")
    indexed, histories = corners.index_main(main)
    gaps = {}
    for f in frames:
        t = clock_time(match, f)
        if t is None:
            continue
        slots = Counter(p.alliance for p in indexed[f])
        missing = []
        for team, history in histories.items():
            same = [p for p in indexed[f] if p.team == team]
            if same and (len(same) > 1 or same[0].source not in ("interpolated", "held", "coasting")):
                continue
            if not same and slots[history[0].alliance] >= 3:
                continue
            p = same[0] if same else replace(history[0], frame=f, t=t, source="missing")
            _, near, reason = corners.gap_anchor(history, p, match["video"]["fps"], min_gap_s)
            if reason:
                continue
            if not same:
                a, b = near[0], near[-1]
                fraction = (f - a.frame) / (b.frame - a.frame) if a != b else 0
                p = replace(p, x_m=a.x_m + fraction * (b.x_m - a.x_m),
                            y_m=a.y_m + fraction * (b.y_m - a.y_m))
            missing.append(p)
        if missing:
            gaps[f] = missing
    return gaps


def plan(gaps, ends, length):
    """Use the calibrated end of the field with Parallax's 1 m midline overlap."""
    schedule = {}
    for frame, missing in gaps.items():
        for camera, blue in sorted(ends.items()):
            teams = sorted(p.team for p in missing if
                           (p.x_m if blue else length - p.x_m) <= length / 2 + 1)
            if teams:
                schedule[frame, camera] = teams
    return schedule


def prepare(out, match, main, result, min_gap_s=.5):
    import pyarrow.parquet as pq
    frames = sorted(set(pq.read_table(out / "tracks.parquet", columns=["frame"])["frame"].to_pylist()))
    tracking_grid(frames, result["fps"], result["process_fps"], result["frame_count"])
    return frames, targets(match, main, frames, min_gap_s)


def associate(main, gaps, calls):
    """Require an unambiguous nearby same-alliance gap in both directions."""
    indexed, _ = corners.index_main(main)
    proposals = defaultdict(list)
    for call in calls:
        f, name = call["frame"], call["camera"]
        for color, x, y, score in call["detections"]:
            if color not in ("red", "blue") or not .5 <= number(score) <= 1:
                continue
            choices = []
            for p in gaps[f]:
                if p.team not in call["teams"] or p.alliance != color:
                    continue
                q = replace(p, track=f"{name}:{p.team}", source="observed", cameras=(name,),
                            x_m=number(x), y_m=number(y), detector_confidence=score,
                            identity_confidence=None, source_t=None, tracker_confidence=None)
                choices.append((corners._distance(p, q), q))
            if not choices:
                continue
            d, q = min(choices, key=lambda pair: pair[0])
            if d > 2.5 or any(alt != q and dist < d + .35 for dist, alt in choices):
                continue
            # A visible teammate is an alternative explanation for this box.
            if any(p.team != q.team and p.alliance == color and p.source == "observed"
                   and corners._distance(p, q) < d + .35 for p in indexed[f]):
                continue
            proposals[f, q.team].append((d, q))
    for candidates in proposals.values():
        d, q = min(candidates, key=lambda pair: pair[0])
        if all(dist >= d + .35 or corners._distance(q, alt) < .7 for dist, alt in candidates):
            yield q


def integrate(out, contract, main, result, min_gap_s=.5):
    """Recompute the schedule before admitting any corner evidence."""
    start = time.monotonic()
    meta = json.loads((out / "gap_detections.json").read_bytes())
    ends = meta["ends"]
    require(meta["sha256"] == result["sha256"] and meta["match_key"] == contract["match_key"]
            and meta["revision"] == models.PARALLAX_REV and meta["models"] == models.PARALLAX
            and meta["tracks_sha256"] == models.sha256(out / "tracks.parquet")
            and meta["result_sha256"] == models.sha256(out / "result.json")
            and ends.keys() <= corners.CORNERS and all(type(b) is bool for b in ends.values()),
            "wrong gap detection run")
    require(meta.get("min_gap_s", .5) == min_gap_s, "wrong gap threshold")
    frames, gaps = prepare(out, contract, main, result, min_gap_s)
    calls = meta["calls"]
    schedule = plan(gaps, ends, contract["field_m"][0])
    require(len(schedule) == len(calls) and all(
        (row["frame"], row["camera"], row["teams"]) == (f, name, teams)
        for row, ((f, name), teams) in zip(calls, schedule.items())), "wrong gap schedule")
    points = associate(main, gaps, calls)
    merged, changes, counts = corners.gap_fills(main, points, ends, result["fps"], contract["field_m"])
    patch = dict(match_key=meta["match_key"], sha256=meta["sha256"], views=sorted(ends),
                 job=meta["job"], counts=counts, changes=changes, mode="gap_only")
    (out / "corner_fills.json").write_text(json.dumps(patch, allow_nan=False))
    info = dict(mode="gap_only", min_gap_s=min_gap_s, calibration=meta.get("calibration"),
                views=sorted(ends), counts=counts, fills=len(changes),
                frames=len(frames), gap_frames=len(gaps), calls=len(calls),
                seconds=time.monotonic() - start, parallax_seconds=meta["seconds"],
                stages=meta["stages"], peak_allocated_bytes=meta["peak_allocated_bytes"])
    return merged, info


def detect(app, video, views, ends, frames, schedule, stages, *, save_boxes=False):
    import cv2
    import torch
    from web.field.detect_bridge import corner_detection_weight

    start = time.monotonic()
    require(app.CORNER_MODEL_PATH and
            app.CORNER_MODEL_PATH.resolve() == Path(CORNER_MODEL).resolve(),
            "expected pinned RT-DETR corner detector")
    detector = app.InferenceJob.view_detector(app.JobConfig(), app.FieldModel.load(app._AUTO_CALIB_SEASON))
    detector.tracking_backend = "detector"
    scale = detector.config.sam3_export_scale
    view_plan = SimpleNamespace(source_frames=frames)
    indices = {f: i for i, f in enumerate(frames)}
    functions = {}
    for name, view in views.items():
        model, _, size = detector._select_unified_detector(name)
        require(model is not None and model is detector.corner_model and model is not detector.model
                and size == 1024, "Parallax fell back to the wrong detector")
        crop = getattr(view.calibration, "robot_track_top_crop", 0.) or 0.
        off = int(view.crop[3] * crop) if app.ROBOT_TRACK_TOP_CROP_ENABLED else 0
        functions[name] = detector.make_frame_detect_fn(view, view_plan, scale, off), off
    torch.cuda.synchronize()
    stages["detector_setup"] = time.monotonic() - start

    start = time.monotonic()
    inference = 0.
    calls = []
    cap = cv2.VideoCapture(str(video))
    try:
        pos = -1
        for (frame, name), teams in schedule.items():
            if frame != pos:
                while pos < frame:
                    require(cap.grab(), "missing video frame")
                    pos += 1
                ok, full = cap.retrieve()
                require(ok, "failed to decode gap frame")
            view = views[name]
            fn, off = functions[name]
            image = cv2.resize(view.extract(full)[off:], None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_AREA)
            before = time.monotonic()
            rows = fn(indices[frame], None, img=image)
            inference += time.monotonic() - before
            boxes, pixels = [], []
            for (x1, y1, x2, y2), color, _, score in rows:
                if not score or color not in ("red", "blue"):
                    continue
                uv = ((x1 + x2) / (2 * scale), y2 / scale + off)
                cal = view.calibration
                xy = app.push_from_camera(cal, cal.image_to_field(uv), detector.config.output_center_push_m)
                if corner_detection_weight(name, xy, detector.field_dims, blue_end=ends[name]) > 0:
                    boxes.append((color, float(xy[0]), float(xy[1]), float(score)))
                    if save_boxes:
                        # Undo the detector resize, top crop and composite panel offset.
                        x, y, w, h = view.crop
                        pixels.append([x + max(0., float(x1/scale)), y + max(0., float(y1/scale+off)),
                                       x + min(w, float(x2/scale)), y + min(h, float(y2/scale+off))])
            calls.append(dict(frame=frame, camera=name, teams=teams, detections=boxes))
            if save_boxes:
                calls[-1]["boxes"] = pixels
    finally:
        cap.release()
    torch.cuda.synchronize()
    stages["corner_detection"] = inference
    stages["decode_crop_projection"] = time.monotonic() - start - inference
    return calls


def run(root, request, out, calibration_cache=None):
    start = time.monotonic()
    video = Path(request["path"]).resolve()
    require(models.sha256(video) == request["sha256"], "recording changed")
    result, match, main = load_main(request, out)
    min_gap_s = number(request.get("min_gap_s", .5))
    frames, gaps = prepare(out, match, main, result, min_gap_s)
    cache = None
    if calibration_cache is not None:
        from .event_calibration import EventCalibration
        cache = EventCalibration(calibration_cache, match, result["sha256"])
    key = match["match_key"]
    stages = dict(schedule=time.monotonic() - start)
    ends, calls, peak = {}, [], 0
    if gaps:
        from .parallax import calibrate
        before = time.monotonic()
        models.verify(root, models.PARALLAX)
        os.chdir(root)
        sys.path.insert(0, str(root))
        if os.name == "nt":
            import portalocker
            sys.modules["fcntl"] = portalocker
        import torch
        from web import app
        from web.field.camera_view import load_views
        from web.field.detect_bridge import corner_blue_end
        torch.cuda.reset_peak_memory_stats()
        stages["parallax_setup"] = time.monotonic() - before
        before = time.monotonic()
        app.field_store.UPLOAD_DIR = out / "calibrations"
        app.field_store.UPLOAD_DIR.mkdir()
        accepted = calibrate(app, video, key, out, corners_only=True, event_cache=cache)
        views = {v.name: v for v in load_views(match["event_key"]) if v.name in accepted}
        require(set(views) == set(accepted), "missing camera geometry")
        for name, view in views.items():
            blue = corner_blue_end(view.calibration, match["field_m"])
            if blue is not None:
                ends[name] = bool(blue)
        schedule = plan(gaps, ends, match["field_m"][0])
        stages["corner_calibration"] = time.monotonic() - before
        print(f"{len(gaps)} gap frames, {len(schedule)} detector calls, blue ends {ends}", flush=True)
        if schedule:
            calls = detect(app, video, views, ends, frames, schedule, stages,
                           save_boxes=request.get("s4_crossings", False))
        peak = torch.cuda.max_memory_allocated()
    meta = dict(match_key=key, sha256=result["sha256"], revision=models.PARALLAX_REV,
                min_gap_s=min_gap_s, calibration=cache.report if cache else None,
                models=models.PARALLAX, job=uuid.uuid4().hex, ends=ends, stages=stages,
                tracks_sha256=models.sha256(out / "tracks.parquet"),
                result_sha256=models.sha256(out / "result.json"), calls=calls,
                peak_allocated_bytes=peak, seconds=time.monotonic() - start)
    (out / "gap_detections.json").write_text(json.dumps(meta, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parallax", type=Path)
    parser.add_argument("request", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--calibration-cache", type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_bytes())
    request.setdefault("cascade", cascade.profile(v2_planning=True))
    run(args.parallax.resolve(), request, args.out.resolve(), args.calibration_cache)
