"""Run the external Crabbots pipeline in an isolated process, without event labels."""

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import cascade
from .clock import refine
from .contract import number, require
from .models import CRABBOTS, CRABBOTS_REV, PARALLAX_REV, main_pins, sha256, verify, verify_checkout


def tracking_grid(frames, fps, process_fps, frame_count):
    """Use decoded track frames, not the sparse countdown OCR cadence."""
    fps, process_fps = number(fps), number(process_fps)
    require(fps > 0 and process_fps > 0, "invalid tracking rate")
    step = max(1, round(fps / process_fps))
    indices = set(frames)
    require(all(type(i) is int for i in indices), "invalid source frame")
    indices = sorted(indices)
    require(len(indices) >= 2 and 0 <= indices[0] < indices[-1] < frame_count
            and all(b - a == step for a, b in zip(indices, indices[1:])),
            "irregular Crabbots source frames")
    return dict(first=indices[0], step=step, fps=fps, frame_count=frame_count)


def link_models(src, dst):
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(dst), str(src)], check=True)
    else:
        dst.symlink_to(src, target_is_directory=True)


def first_camera(found, reader, field, cfg, out):
    """Refit the camera to the tags and save it for the check, also when there is none."""
    from . import camera_check
    note = "too few field points agree"
    image = reader.frame_at(min(60., reader.duration_s / 2)).image
    if found is not None:
        try:
            found, note = camera_check.tag_search(found, reader, field, cfg.calibration.min_inliers)
        except Exception as exc:
            note = f"first camera kept: the tag search failed ({exc})"
        image = found[1]
    checked = dict(camera=found and camera_check.crabbots_view(found[0][0], found[0][2]),
                   note=note, field=camera_check.field_data(field), robots=[])
    camera_check.save(out, image, checked)
    print(f"Tag search: {note}", flush=True)
    return found, checked


def run(root, data, request, out, fast=False, export_clock=False, cascade_root=None,
        v2_planning=False, check_camera=False):
    require(not v2_planning or cascade_root, "--v2-planning requires --cascade")
    start = time.monotonic()
    video = Path(request["path"])
    require(sha256(video) == request["sha256"], "recording changed")
    pins = main_pins(request.get("profile"))
    if request.get("profile"):
        require(fast and v2_planning and cascade_root, "wrong combined configuration")
        verify_checkout(root, CRABBOTS_REV)
        verify_checkout(cascade_root, PARALLAX_REV)
    verify(data / "models", pins)
    out.mkdir(parents=True, exist_ok=True)
    scratch = out / "data"
    scratch.mkdir()
    link_models(data / "models", scratch / "models")
    link_models(data / ".cache", scratch / ".cache")
    sys.path.insert(0, str(root))
    from frctrack import env
    env.setup(scratch)
    from frctrack.__main__ import _field, _keypoint_fields, _seasons
    from frctrack.calibration.keypoints import calibrate_video, keypoint_names
    from frctrack.calibration.reference import save_reference
    from frctrack.config import load_config
    from frctrack.identity.schedule import MatchSchedule
    from frctrack.ingest.video import VideoReader
    from frctrack import run as pipeline
    import torch
    from ultralytics import YOLO

    config = root / "config.yaml"
    args = SimpleNamespace(config=config)
    cfg = load_config(config)
    if v2_planning:
        require(cfg.tracking.association == "offline", "v2 planning requires offline tracking")
    if cascade_root:
        # Crabbots only calls the appearance factory for an installed checkpoint.
        require(cfg.identity.ocr_model == "v6" and cfg.identity.appearance_model == "v2",
                "--cascade requires the Crabbots v6 and v2 configuration")
    cfg = replace(cfg, paths=replace(cfg.paths, data=scratch, runs=out))
    if fast:
        cfg = replace(cfg, ingest=replace(cfg.ingest, process_fps=10),
                      detection=replace(cfg.detection, tta=False))
    match = request["match"]
    key = match["match_key"]
    year = int(key[:4])
    field = _field(args, year)
    season = _seasons(args)[year]
    roster = MatchSchedule(key, *(tuple(n for n in match["alliances"][c] if n)
                                  for c in ("red", "blue")))
    require(len(roster.red) == len(roster.blue) == 3, "incomplete roster")
    torch.cuda.reset_peak_memory_stats()
    reader = VideoReader(video)
    model = YOLO(str(data / "models/keypoints/v3b/best.pt"))
    found = calibrate_video(model, reader, 60., keypoint_names(_keypoint_fields(args)), field)
    if check_camera:
        found, checked = first_camera(found, reader, field, cfg, out)
    require(found is not None, "no automatic field calibration")
    (camera, rms, region, used), image, at = found
    require(rms <= cfg.calibration.max_reproj_px and len(used) >= 6, "poor calibration")
    save_reference(scratch, key.split("_")[0], "automatic", image,
                   {k: v.tolist() for k, v in used.items()}, field.points3d, region,
                   fitted=(camera, rms))
    del model
    print(f"Calibrated at {at}s on {len(used)} landmarks, RMS {rms:.2f}px", flush=True)
    timer = pipeline.TimerReader(scratch / ".cache" / "easyocr")
    rough = pipeline.match_clock(cfg, season, video, None, timer)
    frames = VideoReader(video, 10, t_from=max(0, rough.auto_start_s - 2),
                         t_to=rough.teleop_start_s + 16)
    fit = refine([(f.t_s, timer.read(f.image, season.overlay_timer_rois))
                  for f in frames], rough)
    aligned = replace(rough, auto_start_s=fit["auto"]["start_s"],
                      teleop_start_s=fit["teleop"]["start_s"])
    # Parallax needs evidence of both countdowns through their last ticks.
    # Save actual reads, not a synthetic countdown based on the fitted starts.
    if export_clock:
        frames = VideoReader(video, 3)
        samples = []
        for frame in frames:
            value = timer.read(frame.image, season.overlay_timer_rois)
            if value is not None:
                samples.append((round(frame.t_s * frames.fps), int(value)))
    print(json.dumps(fit), flush=True)
    # The upstream scalar override forces a fixed pause. Inject the complete
    # clock only in this isolated worker, leaving the checkout unchanged.
    models = cascade.install(pipeline, cascade_root, v2_planning) if cascade_root else nullcontext()
    watch = nullcontext()
    if check_camera:
        from . import camera_check
        boxes = camera_check.Boxes(pipeline._on_overlay, .3)
        watch = patch.object(pipeline, "_on_overlay", boxes)
    with patch.object(pipeline, "match_clock", return_value=aligned), models as metrics, watch:
        meta = pipeline.run_match(cfg, season, field, roster, video, out, render=False)
    if check_camera:
        camera_check.save(out, image, dict(checked, robots=boxes.sample()))
    require(meta["space"] == "field", "no field projection")
    if export_clock:
        import pyarrow.parquet as pq
        tracks = pq.read_table(out / "tracks.parquet", columns=["frame"])
        grid = tracking_grid(tracks["frame"].to_pylist(), reader.fps,
                             meta["fps"], reader.n_frames)
        (out / "clock_samples.json").write_text(json.dumps(
            dict(sha256=request["sha256"], samples=samples, tracking_grid=grid)))
    torch.cuda.synchronize()
    result = dict(match_key=key, sha256=request["sha256"], revision=CRABBOTS_REV,
                  fps=reader.fps, frame_count=reader.n_frames,
                  clock_fit=fit, process_fps=meta["fps"], detector_tta=meta["detector_tta"],
                  config_sha256=sha256(config), models=pins, clock=meta["clock"],
                  calibrated_frac=meta["calibrated_frac"], calibration_rms_px=float(rms),
                  landmarks=len(used), field_m=[field.length, field.width],
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  seconds=time.monotonic() - start)
    if request.get("profile"):
        result["profile"] = request["profile"]
    if metrics is not None:
        result.update(cascade=cascade.profile(v2_planning), cascade_metrics=asdict(metrics))
    (out / "result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--export-clock", action="store_true")
    parser.add_argument("--cascade", type=Path, metavar="PARALLAX",
                        help="use Parallax S1 with Crabbots v6 fallback and S4 appearance")
    parser.add_argument("--v2-planning", action="store_true",
                        help="use Crabbots v2 for planning and reserve S4 for identity with --cascade")
    parser.add_argument("--check-camera", action="store_true",
                        help="refit the camera to the AprilTags and save it for synoptic.camera_check")
    for name in ("root", "data", "request", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.root.resolve(), args.data.resolve(), json.loads(args.request.read_text()),
        args.out.resolve(), args.fast, args.export_clock, args.cascade and args.cascade.resolve(),
        args.v2_planning, args.check_camera)
