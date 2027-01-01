"""Find the parts of a match in which the main picture stands still, and set up one camera for each.

  python stretches.py RUN VIDEO --config CRABBOTS/config.yaml --keypoints MODEL.pt

RUN is a folder of a finished Synoptic run with `--check-camera`: it holds `camera.json`,
`camera.jpg`, `result.json` and the `camera_check` folder. Run this in Crabbots'
environment, with its checkout and this repository on PYTHONPATH and FRCTRACK_DATA set.
Crabbots' own setup makes the cameras, unchanged.

It writes RUN/stretches.json: for each part its first and last second in the video, the
camera, and how the picture lies on the one of the run's camera (`moved`).
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from synoptic import camera_check

NEW_PART = 2        # moments in a row that show the same new place
SHORTEST_S = 3      # a shorter part is dropped


def find_parts(moments, same):
    """Group (second, place of the picture) into parts; a place of None is another picture.

    `same` says whether two places put the floor at the same spot. One odd moment does
    not end a part.
    """
    parts, odd = [], []
    for t, place in moments:
        if place is None:
            continue
        if parts and same(place, parts[-1]["places"][0]):
            parts[-1]["end"], odd = t, []
            parts[-1]["places"].append(place)
            continue
        odd = [(s, p) for s, p in odd if same(place, p)] + [(t, place)]
        if not parts or len(odd) == NEW_PART:
            parts.append(dict(start=odd[0][0], end=t, places=[p for _, p in odd]))
            odd = []
    return [p for p in parts if p["end"] - p["start"] >= SHORTEST_S]


def main_picture(run, size):
    """Left, top, right and bottom of the main view, as the camera check found them."""
    for layout in (run / "camera_check").glob("composite_layout_*.json"):
        crop = json.loads(layout.read_text())["cameras"]["main"]["crop"]
        return crop[0], crop[1], crop[0] + crop[2], crop[1] + crop[3]
    return 0, 0, size[0], size[1]


def watch(run, video, picture):
    """Once a second: where the main picture lies on the one that the run's camera was set on."""
    import cv2
    x0, y0, x1, y1 = picture
    reference = cv2.imread(str(run / "camera.jpg"))[y0:y1, x0:x1]
    shift = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1.]])
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    start, end = camera_check.match_times(run)
    for t in np.arange(start, min(end, capture.get(cv2.CAP_PROP_FRAME_COUNT) / fps - .5)):
        capture.set(cv2.CAP_PROP_POS_FRAMES, round(t * fps))
        ok, image = capture.read()
        place = camera_check.register(reference, image[y0:y1, x0:x1]) if ok else None
        yield float(t), None if place is None else shift @ place @ np.linalg.inv(shift)
    capture.release()


class PartReader:
    """Crabbots' video reader, limited to one part."""

    def __init__(self, reader, start, end):
        self.reader, self.start, self.duration_s, self.size = reader, start, end - start, reader.size

    def frame_at(self, t):
        return self.reader.frame_at(self.start + min(max(t, 0), self.duration_s))


def set_cameras(run, video, parts, config, keypoints, season):
    from frctrack.__main__ import _field, _keypoint_fields
    from frctrack.calibration.keypoints import calibrate_video, keypoint_names
    from frctrack.config import load_config
    from frctrack.ingest.video import VideoReader
    from ultralytics import YOLO
    from synoptic.crabbots import first_camera
    settings = SimpleNamespace(config=config)
    field, names, reader = _field(settings, season), keypoint_names(_keypoint_fields(settings)), VideoReader(video)
    model = YOLO(str(keypoints))
    for part in parts:
        out = run / f"stretch_{int(part['start'])}"
        out.mkdir(exist_ok=True)
        view = PartReader(reader, part["start"], part["end"])
        found = calibrate_video(model, view, min(60., view.duration_s / 2), names, field)
        camera = first_camera(found, view, field, load_config(config), out)[1]
        moved = np.median([p / p[2, 2] for p in part["places"]], axis=0)
        yield dict(start=part["start"], end=part["end"], moved=moved.tolist(),
                   camera=camera["camera"], note=camera["note"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("video", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--keypoints", type=Path, required=True)
    parser.add_argument("--season", type=int, default=2026)
    args = parser.parse_args()
    import cv2
    first = json.loads((args.run / "camera.json").read_text())
    if not first["camera"]:
        parser.error("the run has no camera to compare with")
    view = camera_check.View(first["camera"])
    height, width = cv2.imread(str(args.run / "camera.jpg")).shape[:2]
    picture = main_picture(args.run, (width, height))

    def same(one, other):
        return camera_check.close(camera_check.drift(view, first["field"], np.array(picture, float), one, other))

    parts = find_parts(watch(args.run, args.video, picture), same)
    print("parts:", [(p["start"], p["end"]) for p in parts], flush=True)
    result = list(set_cameras(args.run, args.video, parts, args.config, args.keypoints, args.season))
    (args.run / "stretches.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
