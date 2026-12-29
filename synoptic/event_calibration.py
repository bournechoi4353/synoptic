"""Validate and reuse event corner geometry across isolated Parallax workers."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

from . import models


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


class EventCalibration:
    """Cache geometry only. Always inspect the current broadcast before using it."""

    def __init__(self, directory, match, video_hash):
        self.directory = Path(directory).resolve()
        self.video_hash = video_hash
        self.match = match
        self.report = dict(reused=[], solved=[], checks={}, skipped=[], validation_seconds=0.)

    def restore(self, app, video, field, layout):
        signature = dict(schema=1, event=self.match["event_key"], season=field.season,
                         field_m=self.match["field_m"], parallax=models.PARALLAX_REV,
                         keypoints=models.PARALLAX[models.KEYPOINT_MODEL],
                         origins={cam: view.crop[:2] for cam, view in layout.items()})
        self.signature = json.loads(json.dumps(signature))
        self.path = self.directory / (_digest(self.signature) + ".json")
        self.report["cache_key"] = self.path.stem
        self.entries = {}
        accepted, skipped = {}, set()
        if not self.path.exists():
            return accepted, skipped
        try:
            data = json.loads(self.path.read_bytes())
            if (data.pop("digest") != _digest(data) or data["signature"] != self.signature
                    or not isinstance(data["cameras"], dict)):
                raise ValueError("invalid event calibration")
        except (OSError, ValueError, AttributeError, TypeError, KeyError):
            self.report["invalid"] = True
            return accepted, skipped

        start = time.monotonic()
        for cam, view in layout.items():
            entry = data["cameras"].get(cam)
            # A failed solve on one video is not evidence about another match.
            if entry is None:
                if data.get("video_sha256") == self.video_hash:
                    skipped.add(cam)
                continue
            try:
                calibration, check = self.validate(app, video, field, cam, view, entry)
            except (KeyError, TypeError, ValueError, IndexError, AttributeError, OverflowError):
                calibration, check = None, {"invalid": True}
            self.report["checks"][cam] = check
            if calibration is not None:
                self.entries[cam] = entry
                accepted[cam] = calibration
        self.report.update(validation_seconds=time.monotonic() - start,
                           reused=sorted(accepted), skipped=sorted(skipped))
        return accepted, skipped

    @staticmethod
    def validate(app, video, field, cam, view, entry):
        cal = app.field_store.CameraCalibration.from_json(entry["calibration"])
        # The broadcast splitter can shift the bottom/right boundary by a
        # few pixels. The top-left origin must still match the cache key.
        size = tuple(view.crop[2:])
        if (cal.field_season != field.season or len(cal.image_size) != 2
                or any(abs(a - b) > 4 for a, b in zip(cal.image_size, size))):
            return None, {"incompatible": True}
        cal = replace(cal, image_size=size, masks=list(view.masks),
                      crop_region=(0, 0, *size) if cal.crop_region else None)
        solver = app.auto_calibrate
        cfg = app._auto_calib_cfg(cam, field)
        detect = solver.make_detect_fn(families=field.tag_family)
        check = solver.validate_across_window(cal, video, view.crop, field, cfg, detect)
        # If tags were only readable in a narrower solve window, retry there.
        # Never let a narrower check override evidence of drift.
        if not check["frames"] and tuple(entry["window"]) != tuple(cfg.window):
            cfg = replace(cfg, window=tuple(entry["window"]))
            check = solver.validate_across_window(cal, video, view.crop, field, cfg, detect)
        check.update(source_match=entry["match_key"], gate_m=cfg.drift_max_m)
        if (check["frames"] < 2 or check["verify_gate_tags"] < solver.verify_min_tags(cfg)
                or check["worst_m"] > cfg.drift_max_m):
            return None, check
        return cal, check

    def save(self, accepted, history):
        for cam, cal in accepted.items():
            if cam in self.entries:
                continue
            self.entries[cam] = dict(calibration=cal.to_json(), window=history[cam][-1]["window"],
                                     match_key=self.match["match_key"])
            self.report["solved"].append(cam)
        if not accepted or not self.report["solved"]:
            return
        data = dict(signature=self.signature, cameras=self.entries, video_sha256=self.video_hash)
        data["digest"] = _digest(data)
        self.directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.directory, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(data, allow_nan=False).encode())
        try:
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)
