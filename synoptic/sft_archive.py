"""Build image-space bumper supervision without assuming shared camera calibration.

Only Hopper qualifications and one San Diego development clip are eligible. No evaluation matches, truth files,
or derived solver assignments are consulted. Coordinates are in resized pixels.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import time

import cv2
import numpy as np


PARA = "runs/train/det_v5_yolo26l_1280/weights/best.pt"
CRAB = "detector/vH2/best.pt"
SCHEMA = "hopper-bumpers-1"
SAN_DIEGO = "2026casnd_qm14"


def eligible(video):
    if video.parent.name == "2026casnd" and video.stem == SAN_DIEGO:
        return video.suffix == ".mp4" and not video.is_symlink()
    return (video.parent.name == "2026hop"
            and re.fullmatch(r"2026hop_qm[1-9][0-9]*\.mp4", video.name)
            and video.stem != "2026hop_qm45" and not video.is_symlink())


def pair_boxes(para, crab):
    """Return bottom-center, color, confidence and size from one-to-one overlaps."""
    pairs = []
    for i, a in enumerate(para):
        if a[5] not in (3, 4) or a[4] < .55:
            continue
        for j, b in enumerate(crab):
            if b[5] != 2 or b[4] < .55:
                continue
            x1, y1, x2, y2 = [float((a[k]+b[k])/2) for k in range(4)]
            if not (1 < x1 < x2 < 1279 and 1 < y1 < y2 < 468):
                continue
            area = sum((r[2]-r[0])*(r[3]-r[1]) for r in (a, b))
            overlap = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
            if area <= overlap or overlap < .55 * (area-overlap):
                continue
            score = min(a[4], b[4]) * overlap / (area-overlap)
            pairs.append((score, i, j, [(x1+x2)/4-.25, (y2+.5)*240/469-.5,
                                        a[5]-3, score, (x2-x1)/2, (y2-y1)*240/469]))
    used, targets = set(), []
    for _, i, j, point in sorted(pairs, reverse=True):
        if ("p", i) in used or ("c", j) in used:
            continue
        if any(abs(point[0]-p[0]) < 6 and abs(point[1]-p[1]) < 5 for p in targets):
            continue
        targets.append(point)
        used.update([("p", i), ("c", j)])
    return targets[:6]


def sample(video, count):
    """Uniform one-second samples of the main crop. Do not infer match time."""
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if (not 58 < fps < 61 or cap.get(3) != 1280 or cap.get(4) != 720
                or cap.get(7) < fps*(10+count)):
            raise ValueError("unexpected video geometry, rate or duration")
        indices = [round(fps*(10+i)) for i in range(count)]
        if not cap.set(1, indices[0]):
            raise ValueError("cannot seek")
        # Sequential decode avoids repeated GOP seeks.
        previous = indices[0]-1
        for index in indices:
            for _ in range(index-previous-1):
                if not cap.grab():
                    raise ValueError("truncated clip")
            ok, frame = cap.read()
            if not ok or int(cap.get(1)) != index+1 or frame.shape != (720, 1280, 3):
                raise ValueError("invalid frame")
            previous = index
            if video.stem == SAN_DIEGO:
                # Main-view overlay from this clip's composite layout.
                frame[46:84, 860:980] = 0
            yield index, frame[:469].copy()
    finally:
        cap.release()


def detectors(root):
    from .models import PARALLAX, CRABBOTS, verify
    from ultralytics import YOLO

    engines, pins = [], {}
    for folder, key, weights, expected in (
        (root / "parallax", PARA, PARALLAX, {3: "blue_bumper", 4: "red_bumper"}),
        (root.parent / "crabbotsAI/frctrack_data/models", CRAB, CRABBOTS, {2: "bumper"}),
    ):
        verify(folder, {key: weights[key]})
        model = YOLO(str(folder / key))
        if any(model.names[k] != v for k, v in expected.items()):
            raise ValueError("wrong teacher schema")
        engines.append(model)
        pins[key] = weights[key]

    def infer(images):
        batches = []
        for model in engines:
            results = model(images, conf=.55, imgsz=960, device=0, verbose=False)
            batches.append([r.boxes.data.tolist() for r in results])
        if any(len(rows) != len(images) for rows in batches):
            raise ValueError("incomplete teacher batch")
        return [pair_boxes(a, b) for a, b in zip(*batches)]

    return infer, pins


def cache_video(video, output, count, infer, pins):
    if not eligible(video):
        raise ValueError("not an eligible training video")
    path = output / f"{video.stem}.npz"
    digest = hashlib.sha256()
    with video.open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            digest.update(chunk)
    meta = dict(schema=SCHEMA, key=video.stem, sha256=digest.hexdigest(), pins=pins, count=count)
    if path.exists():
        with np.load(path, allow_pickle=False) as existing:
            if json.loads(str(existing["meta"])) != meta:
                raise ValueError("incompatible cache")
        return "cached"
    images, labels, indices, batch = [], [], [], []
    for n, item in enumerate(sample(video, count), 1):
        batch.append(item)
        if len(batch) == 8 or n == count:
            rows = infer([image for _, image in batch])
            if len(rows) != len(batch):
                raise ValueError("missing predictions")
            for (index, frame), points in zip(batch, rows):
                if not points:
                    continue
                indices.append(index)
                rgb = cv2.cvtColor(cv2.resize(frame, (640, 240), interpolation=cv2.INTER_AREA),
                                   cv2.COLOR_BGR2RGB)
                images.append(rgb)
                labels.append(points)
            batch.clear()
    if not labels:
        raise ValueError("no teacher agreement")
    temp = path.with_suffix(".tmp")
    with temp.open("xb") as stream:
        np.savez(stream, meta=json.dumps(meta), images=np.stack(images),
                 labels=json.dumps(labels), indices=indices)
    temp.replace(path)
    return dict(frames=len(images), targets=sum(map(len, labels)))


def main(root, output, limit, count, san_diego=False):
    sys.path.insert(0, str(root / "extra"))
    cv2.setNumThreads(1)
    videos = root.parent / "crabbotsAI/frctrack_data/videos/2026/2026hop"
    candidates = sorted((p for p in videos.glob("*.mp4") if eligible(p)),
                        key=lambda p: hashlib.sha256(p.name.encode()).digest())
    if san_diego:
        candidates = [videos.parent / "2026casnd" / f"{SAN_DIEGO}.mp4"]
        limit = 1
    if not 1 <= limit <= len(candidates) or not 1 <= count <= 160:
        raise ValueError("invalid sample size")
    output.mkdir(parents=True, exist_ok=True)
    infer, pins = detectors(root)
    start = time.monotonic()
    for path in candidates[:limit]:
        if (output / "STOP").exists() or shutil.disk_usage(output).free < 15 * 1024**3:
            raise RuntimeError("stop requested or low disk space")
        try:
            result = cache_video(path, output, count, infer, pins)
        except (ValueError, cv2.error) as exc:
            result = {"skipped": str(exc)}
        print(json.dumps(dict(key=path.stem, seconds=round(time.monotonic()-start, 1),
                              result=result)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--count", type=int, default=160)
    parser.add_argument("--san-diego", action="store_true", help="only cache the San Diego pilot")
    main(**vars(parser.parse_args()))
