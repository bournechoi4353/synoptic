"""Fresh, source-frame bumper reads for ambiguous crossings and lost robots."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time

from . import cascade, gap_detector, models, recovery
from .contract import require
from .fusion import load_main

DETECTOR = "runs/train/det_v5_yolo26l_1280/weights/best.pt"


def projections(out):
    """Project the track onto the original broadcast, not a scaled replay."""
    import cv2
    import numpy as np
    from frctrack.calibration.camera import Camera, FloorMap

    raw = recovery.read(out / "homography.json")
    cameras = {r["name"]: Camera.from_json(r["camera"]) for r in raw["references"]}
    panels = {}
    for path in (out / "calibrations").glob("composite_layout_*.json"):
        panels.update(recovery.read(path)["cameras"])
    corners = {}
    for name in ("corner_left", "corner_right"):
        files = list((out / "calibrations").glob(f"calibration_*_{name}__*.json"))
        if len(files) == 1 and name in panels:
            cal = recovery.read(files[0])["calibration"]
            if cal["mode"] == "pinhole":
                corners[name] = [np.asarray(cal[k], dtype=float) for k in ("rvec", "tvec", "K", "D")]

    def project(p, name):
        xyz = np.array([[p.x_m, p.y_m, .18]], dtype=float)
        if name == "main":
            ref = min(raw["registrations"], key=lambda r: abs(p.frame - r["frame"]))
            mapping = FloorMap(cameras[ref["ref"]], np.asarray(ref["M"]))
            u, v = mapping.point_to_pixel(xyz)[0]
            return float(u), float(v)
        if name not in corners:
            return None
        x, y, w, h = panels[name]["crop"]
        u, v = cv2.projectPoints(xyz, *corners[name])[0][0, 0]
        if 0 <= u < w and 0 <= v < h:
            return x + float(u), y + float(v)
        return None
    return project


def tiles(video, out, jobs):
    """Decode once, sharing a source image among all targets on its frame."""
    import cv2
    project = projections(out)
    cap = cv2.VideoCapture(str(video))
    pos = -1
    try:
        for key in sorted(jobs):
            p, _ = jobs[key]
            if pos != p.frame:
                while pos < p.frame:
                    require(cap.grab(), "recheck frame missing")
                    pos += 1
                ok, frame = cap.retrieve()
                require(ok, "recheck decode failed")
            h, w = frame.shape[:2]
            for name in p.cameras:
                center = project(p, name)
                if center is None:
                    continue
                x, y = center
                if not (0 <= x < w and 0 <= y < h):
                    continue
                left = max(0, min(round(x) - 208, w - 416))
                top = max(0, min(round(y) - 158, h - 256))
                yield key, name, x-left, y-top, frame[top:top+256, left:left+416].copy()
    finally:
        cap.release()


def select(boxes, names, alliance, u, v):
    """A nearby bumper must win by a margin even when teammates touch."""
    candidates = []
    for x, y, a, b, score, label in boxes:
        if names[int(label)] != alliance + "_bumper" or a-x < 20 or b-y < 8:
            continue
        dist = math.hypot((u-(x+a)/2)/(a-x), (v-(y+b)/2)/max(b-y, .42*(a-x)))
        if dist <= .78:
            candidates.append((dist, (x, y, a, b)))
    candidates.sort()
    if candidates and (len(candidates) == 1 or candidates[1][0] > candidates[0][0]+.20):
        return candidates[0][1]
    return None


def run(request, out, crab, data, px):
    import torch
    from ultralytics import YOLO
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    video = Path(request["path"])
    require(models.sha256(video) == request["sha256"], "recording changed")
    models.verify(px, {k: models.PARALLAX[k] for k in (DETECTOR, cascade.S1)})
    models.verify(data / "models", {"ocr/v6/model.safetensors": models.CRABBOTS["ocr/v6/model.safetensors"]})
    sys.path[:0] = [str(crab), str(px)]
    from frctrack.identity.ocr import load_reader
    from web.students.digit_reader import DigitReader
    result, match, main = load_main(request, out)
    merged, _ = gap_detector.integrate(out, match, main, result, request["min_gap_s"])
    directory = out / "parallax"
    inputs = recovery.inputs(out, directory)
    jobs = recovery.plan(out, match, main, merged, request, result, directory)
    reads = {key: [] for key in jobs}
    stats = cascade.Metrics()
    phases = dict(plan=time.monotonic() - start)
    print(f"Rechecking {len(jobs)} team positions", flush=True)
    detector = YOLO(str(px / DETECTOR))
    reader = cascade.CascadeReader(DigitReader(px / cascade.S1, device="cuda"),
                                   load_reader(data / "models/ocr/v6"), stats)
    phases["load"] = time.monotonic()-start-sum(phases.values())
    detect_s = 0.
    def batch(parts):
        nonlocal detect_s
        before = time.monotonic()
        predictions = detector.predict([t[-1] for t in parts], conf=.25, imgsz=416, device=0,
                                       batch=len(parts), half=True, verbose=False)
        crops, keys, rosters = [], [], []
        for (key, camera, u, v, image), pred in zip(parts, predictions, strict=True):
            p, _ = jobs[key]
            box = select(pred.boxes.data.cpu().tolist(), pred.names, p.alliance, u, v)
            if box is None:
                continue
            x, y, a, b = box
            # Read the near face and leave a small margin around the digits.
            dx = (a-x)*.05
            crops.append(image[max(0, int(y+.31*(b-y))):int(b+.09*(b-y)),
                               max(0, int(x-dx)):int(a+dx)])
            keys.append((key, camera))
            rosters.append(match["alliances"][p.alliance])
        detect_s += time.monotonic() - before
        for (key, camera), roster, (scores, quality) in zip(
                keys, rosters, reader.score_batch(crops, rosters), strict=True):
            winner = max(range(len(scores)), key=scores.__getitem__)
            reads[key].append(dict(camera=camera, team=roster[winner], posterior=float(scores[winner]),
                                   quality=float(quality)))

    pending = []
    for tile in tiles(video, out, jobs):
        pending.append(tile)
        if len(pending) == 24:
            batch(pending)
            pending.clear()
    if pending:
        batch(pending)
    torch.cuda.synchronize()
    phases.update(bumper_detection=detect_s, s1=stats.s1_seconds, v6=stats.v6_seconds)
    phases["decode_other"] = time.monotonic()-start-sum(phases.values())
    appearance = None
    if request.get("s4_crossings"):
        from . import crossings
        del detector, reader
        appearance, times = crossings.extract(video, out, merged, px, stats)
        phases.update(times)
    seconds = time.monotonic()-start
    records = [dict(frame=f, team=t, reads=reads[f,t]) for f, t in sorted(reads)]
    obj = dict(inputs=inputs, rows=records, metrics=asdict(stats), stages=phases, seconds=seconds,
               peak_allocated_bytes=torch.cuda.max_memory_allocated())
    if appearance:
        obj["appearance"] = appearance
    (out / "rechecks.json").write_text(json.dumps(obj, allow_nan=False))
    print(phases, stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("request", "out", "crab", "data", "parallax"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    req = recovery.read(args.request)
    req.setdefault("cascade", cascade.profile(v2_planning=True))
    run(req, args.out.resolve(), args.crab.resolve(), args.data.resolve(), args.parallax.resolve())
