"""Local-only benchmark in a dedicated, clean Parallax checkout."""

import argparse
import asyncio
from dataclasses import replace
import json
import os
import shutil
from pathlib import Path
import sys
import threading
import time
import uuid
from unittest.mock import patch

from .contract import require
from .models import PARALLAX, PARALLAX_REV, sha256, verify
from .__main__ import fingerprint


def clock_reads(data, digest):
    require(data["sha256"] == digest, "clock recording mismatch")
    reads = [(frame, value) for frame, value in data["samples"] if value is not None]
    previous = -1
    for frame, value in reads:
        require(type(frame) is int and frame > previous and type(value) is int
                and 0 <= value <= 180, "invalid countdown sample")
        previous = frame
    require(reads, "missing countdown")
    return reads


def digit_reader(directory):
    import easyocr
    reader = easyocr.Reader(["en"], detector=False, model_storage_directory=str(directory),
                            download_enabled=False)
    lock = threading.Lock()

    def read(image, config=""):
        with lock:
            rows = reader.recognize(image, allowlist="0123456789:")
        return rows[0][1] if rows and rows[0][2] >= .5 else ""

    return read


def export_replay(app, api, request, job_id):
    """Select this job, not the event database's latest or best previous replay."""
    match = request["match"]
    key = match["match_key"]
    event = key.split("_")[0]
    directory = app.REPLAYS_DIR / job_id
    metadata = json.loads((directory / "meta.json").read_bytes())
    summary = metadata["summary"]
    require(summary.get("path_source") == "whole_match" and
            summary.get("whole_match", {}).get("status") == "complete",
            f"missing whole-match solution: {summary.get('whole_match')}")
    require({p["label"] for p in summary.get("periods", [])} >= {"auto", "teleop"},
            "missing match periods")
    video = Path(request["path"]).resolve()
    require(sha256(video) == request["sha256"], "recording changed")
    replay = dict(id=job_id, source_video_path=str(video))
    md, reason = api.loader.build_match(event, key, replay, metadata, False,
                                        match, int(event[:4]))
    require(md is not None, str(reason))
    md.replay_dir = str(directory)
    with patch.object(api, "_load", return_value=([md], [])):
        export = api._match_sync(event, key, None)
    row = export["match"]
    require(row["timeline"] and row["alliances"] == match["alliances"]
            and any(r["path"]["frame"] for r in row["robots"]), "incomplete replay")
    row["timeline"]["video"]["fingerprint"] = fingerprint(video)
    return export


def calibrate(app, video, key, out):
    event = key.split("_")[0]
    solver = app.auto_calibrate
    field = app.FieldModel.load(app._AUTO_CALIB_SEASON)
    solver.ensure_event_layout(event, video)
    layout = app._auto_calib_layout(event)
    require("main" in layout, "missing main view")
    require(not any(app.field_store.load_versions(event, cam) for cam in layout),
            "benchmark requires a clean calibration store")
    history, accepted = {}, {}

    def record(cam, result, cfg):
        row = result.record
        history.setdefault(cam, []).append(dict(window=cfg.window, result=row))
        (out / "calibration.json").write_text(json.dumps(history, default=str))
        if row["status"] == "ready" and result.calibration is not None:
            accepted[cam] = result.calibration

    for window in (None, (35., 82.), (18., 170.), (85., 145.)):
        rejected, configs = {}, {}
        for cam, view in layout.items():
            if cam in accepted:
                continue
            base = app._auto_calib_cfg(cam, field)
            cfg = replace(base, window=window or base.window, jev_verify=False)
            if window and cam.startswith("corner"):
                # A tight cluster of tags can fit an impossible lens. Require
                # more tags on retries to invoke the independent landmark fit.
                cfg = replace(cfg, min_tags=max(cfg.min_tags, 6))
            result = solver.run_camera(video, key, cam, view.crop, field, [],
                                       cfg=cfg, masks=view.masks)
            record(cam, result, cfg)
            if cam.startswith("corner") and cam not in accepted:
                rejected[cam] = dict(record=dict(result.record, crop=list(view.crop)),
                                     video=video, masks=view.masks)
                configs[cam] = cfg
        if len(rejected) >= 2:
            for cam, data in rejected.items():
                cfg = configs[cam]
                data["median"] = solver.median_frame(video, layout[cam].crop,
                                                     *cfg.window, cfg.median_frames)
            try:
                joint = solver.run_joint(rejected, field, configs)
            except app.CalibrationError as exc:
                print("Joint lens unavailable:", exc, flush=True)
            else:
                for cam, candidate in joint.items():
                    record(cam, candidate, configs[cam])
        if len(accepted) == len(layout):
            break
    require("main" in accepted, "main calibration unavailable")
    for cam, cal in accepted.items():
        app.field_store.save_version(event, cam, cal)
    return sorted(accepted)


async def benchmark(root, request, out, clock=None, easyocr=None):
    video = Path(request["path"]).resolve()
    request = dict(request, path=str(video))
    require(sha256(video) == request["sha256"], "recording changed")
    verify(root, PARALLAX)
    out.mkdir(parents=True, exist_ok=False)
    os.chdir(root)
    sys.path.insert(0, str(root))
    if os.name == "nt":
        import portalocker
        sys.modules["fcntl"] = portalocker
    from web import app
    from web.scouting import api
    from web.students import s4_embedder
    import torch

    match = request["match"]
    key = match["match_key"]
    event = key.split("_")[0]
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    app.field_store.UPLOAD_DIR = out / "calibrations"
    app.field_store.UPLOAD_DIR.mkdir()
    views = calibrate(app, video, key, out)
    await app.database.init_db()
    app.current_event = {"event_key": event}
    settings = dict(team_reader="local", gallery_enabled=False, robot_embedder="s4",
                    window_labels_reader="student_only", whole_match=True,
                    gdrive_upload=False, gdrive_upload_video=False,
                    corner_drop_on_fail=True, corner_same_view_fallback=False,
                    corner_per_match_calib=False)
    job = app.InferenceJob(uuid.uuid4().hex, video, match_key=key,
                           config=app.JobConfig(settings))
    job.match_blue_teams = list(map(str, match["alliances"]["blue"]))
    job.match_red_teams = list(map(str, match["alliances"]["red"]))
    job.match_teams = job.match_blue_teams + job.match_red_teams
    if clock:
        reads = clock_reads(json.loads(clock.read_bytes()), request["sha256"])
        job._scan_match_clock = lambda: reads
    # timm's local model registry expects a model name, not a Hub repository.
    backbone = s4_embedder.BACKBONE.removeprefix("timm/")
    ocr = digit_reader(easyocr) if easyocr else app.pytesseract.image_to_string
    with patch.object(s4_embedder, "BACKBONE", backbone), \
            patch.object(app.pytesseract, "image_to_string", ocr):
        await job.process_video()
    torch.cuda.synchronize()
    result = dict(match_key=key, sha256=request["sha256"], revision=PARALLAX_REV,
                  models=PARALLAX, settings=settings, calibrated_views=views,
                  clock_sha256=sha256(clock) if clock else None,
                  ocr="easyocr" if easyocr else "tesseract",
                  job=job.job_id, status=job.status, error=job.error,
                  seconds=time.monotonic() - start, gpu=torch.cuda.get_device_name(),
                  peak_allocated_bytes=torch.cuda.max_memory_allocated())
    (out / "result.json").write_text(json.dumps(result, indent=2))
    require(job.status == "completed", str(job.error))
    export = export_replay(app, api, request, job.job_id)
    (out / "match.json").write_text(json.dumps(export, allow_nan=False))
    fuel = app.REPLAYS_DIR / job.job_id / "floor_fuel.json.gz"
    if fuel.is_file():
        shutil.copyfile(fuel, out / fuel.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "request", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--clock", type=Path)
    parser.add_argument("--easyocr", type=Path)
    args = parser.parse_args()
    asyncio.run(benchmark(args.root.resolve(), json.loads(args.request.read_text()),
                          args.out.resolve(), args.clock and args.clock.resolve(),
                          args.easyocr and args.easyocr.resolve()))
