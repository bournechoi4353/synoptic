"""Fresh pre-tracking detections for the offline 2026 composite-video experiments."""

from bisect import bisect_right
import json
import math
from pathlib import Path
import sys

from .models import CRABBOTS, PARALLAX, verify


_DATA = Path("Y:/crabbotsAI/frctrack_data")
_FIELD = (16.541, 8.069)


def _layout(directory):
    files = list(directory.glob("composite_layout_*.json"))
    if len(files) != 1:
        raise ValueError(f"expected one composite layout in {directory}")
    layout = json.loads(files[0].read_bytes())
    views = {}
    for name, view in layout["cameras"].items():
        pattern = f"calibration_{layout['event_key']}_{name}__*.json"
        for path in sorted(directory.glob(pattern), reverse=True):
            record = json.loads(path.read_bytes())
            if record.get("rejected"):
                continue
            calibration = record["calibration"]
            if calibration["image_size"] != view["crop"][2:]:
                raise ValueError(f"{name} calibration size mismatch")
            views[name] = (view, calibration)
            break
    if "main" not in views:
        raise ValueError("missing main calibration")
    return tuple(layout["frame_size"]), views


def _crab_projection(path, offset):
    import numpy as np
    from frctrack.calibration.camera import Camera, FloorMap

    hom = json.loads(path.read_bytes())
    if hom["space"] != "field":
        raise ValueError("Crabbots main camera not field calibrated")
    cameras = {r["name"]: Camera.from_json(r["camera"]) for r in hom["references"]}
    regs = sorted(hom["registrations"], key=lambda r: r["frame"])
    keys = [r["frame"] for r in regs]
    maps = [FloorMap(cameras[r["ref"]], np.asarray(r["M"])) for r in regs]

    def project(index, pixel):
        i = bisect_right(keys, index) - 1
        if i < 0:
            return None
        floor = maps[i]
        point = floor.to_field([pixel])[0]
        # Same near-bumper to robot-centre correction as frctrack.run.robot_centre.
        direction = point - floor.cam.position()[:2]
        return point + offset * direction / max(1e-6, np.linalg.norm(direction))

    return project


def _models(crab, views):
    root = Path("crab903736e").resolve()
    para = Path("parallax").resolve()
    for directory in (root, para, Path("extra").resolve()):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    from frctrack.config import load_config
    from frctrack.detection.infer import Detector
    from web.field.calibration import CameraCalibration
    from web.field.detect_schema import DetectionSchema
    import supervision as sv
    from ultralytics import YOLO

    cfg = load_config(root / "config.yaml")
    weights = [f"detector/{v}/best.pt" for v in cfg.detection.weights.split("+")]
    verify(_DATA / "models", {w: CRABBOTS[w] for w in weights})
    detector = Detector([_DATA / "models" / w for w in weights], cfg.detection,
                        augment=cfg.detection.tta)
    project = _crab_projection(crab / "homography.json", cfg.calibration.centre_offset_m)

    def unified(model_name, size):
        path = f"runs/train/{model_name}/weights/best.pt"
        verify(para, {path: PARALLAX[path]})
        model = YOLO(str(para / path))
        schema = DetectionSchema.from_names(model.names)

        def detect(image):
            result = model(image, conf=.35, imgsz=size, verbose=False)[0]
            bumpers, _, _, _ = schema.split_unified(sv.Detections.from_ultralytics(result))
            return bumpers

        return detect

    main = unified("det_v5_yolo26l_1280", 960)
    corner = unified("det_v5_rtdetrl_1024", 1024) if len(views) > 1 else None
    return detector, project, {
        name: (view, CameraCalibration.from_json(cal), main if name == "main" else corner)
        for name, (view, cal) in views.items()
    }


def _detect(index, frame, detector, project, views):
    # Crabbots sees the full broadcast; Parallax sees individual panels. Only
    # the main view has a Crabbots registration. Corners share Parallax poses.
    robots = detector([frame])[0]
    for name, (view, calibration, detect) in views.items():
        left, top, width, height = view["crop"]
        crop = frame[top:top + height, left:left + width]

        def full(box):
            x1, y1, x2, y2 = map(float, box)
            return [left + x1, top + y1, left + x2, top + y2]

        candidates = [("para", full(box), full(box), score, color)
                      for box, color, score in detect(crop)]
        for robot in robots:
            box = list(map(float, robot.xyxy))
            bumper = None if robot.bumper_xyxy is None else list(map(float, robot.bumper_xyxy))
            candidates.append(("crab", box, bumper, robot.conf, robot.alliance))
        for engine, box, bumper, score, color in candidates:
            x1, y1, x2, y2 = bumper or box
            u, v = (x1 + x2) / 2 - left, y2 - top
            cy = (y1 + y2) / 2 - top
            if not (0 <= u < width and 0 <= cy < height and v <= height):
                continue
            if any(x <= u <= x + w and y <= cy <= y + h
                   for x, y, w, h in view.get("masks", ())):
                continue
            if engine == "crab" and name == "main":
                point = project(index, (left + u, top + v))
            else:
                point = calibration.image_to_field((u, v))
            if point is None:
                continue
            x, y = map(float, point)
            if not (-.5 <= x <= _FIELD[0] + .5 and -.5 <= y <= _FIELD[1] + .5):
                continue
            if not math.isfinite(score) or x1 >= x2 or y1 >= y2:
                continue
            row = dict(engine=engine, camera=name, box=box, x=x, y=y, score=float(score),
                       alliance=color if color in ("red", "blue") else None)
            if bumper is not None:
                row["bumper_box"] = bumper
            yield row


def frames(video: Path, crab: Path, para: Path, indices: list[int]):
    """Yield source-frame index, unmodified BGR image and untracked observations."""
    if not indices:
        return
    if any(i < 0 for i in indices):
        raise ValueError("negative source frame")
    import cv2

    size, views = _layout(para / "calibrations")
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise OSError(f"cannot open {video}")
        models = _models(crab, views)
        cursor = 0
        for index in indices:
            if index < cursor or index - cursor > 60:
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                    raise OSError(f"cannot seek to frame {index}")
                cursor = index
            while cursor < index:
                if not capture.grab():
                    raise OSError(f"cannot skip frame {cursor}")
                cursor += 1
            ok, image = capture.read()
            if not ok:
                raise OSError(f"cannot read frame {index}")
            cursor += 1
            if image.shape[1::-1] != size:
                raise ValueError("video and composite layout size mismatch")
            yield index, image, list(_detect(index, image, *models))
    finally:
        capture.release()
