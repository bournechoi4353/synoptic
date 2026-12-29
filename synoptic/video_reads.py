"""Batched appearance and bumper evidence for offline video experiments."""

import math
from pathlib import Path
import sys


def _models():
    # Only the video worker needs the two source trees and inference packages.
    for directory in ("crab903736e", "parallax", "extra"):
        path = str(Path(directory).resolve())
        if path not in sys.path:
            sys.path.insert(0, path)

    import torch
    from frctrack.identity.appearance import Embedder, robot_picture
    from frctrack.identity.trocr import TrOcrReader
    from web.students.digit_reader import DigitReader

    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = Path("Y:/crabbotsAI/frctrack_data/models")
    return (robot_picture, Embedder(models / "appearance/v2/best.pt", device),
            TrOcrReader(models / "ocr/v6", device),
            DigitReader(Path("parallax/data/teacher/models/s1_digits.pt"), device=device))


def _clip(box, width, height):
    if box is None or len(box) != 4 or not all(map(math.isfinite, box)):
        return None
    left, top, right, bottom = box
    left, top = max(0, left), max(0, top)
    right, bottom = min(width, right), min(height, bottom)
    if right - left >= 1 and bottom - top >= 1:
        return left, top, right, bottom


def _crops(frame, bumper):
    """TrOCR sees the near face; S1 expects the full bumper plus 25% padding."""
    left, top, right, bottom = bumper
    width, height = right - left, bottom - top
    face = .55 * height
    # Match frctrack.run.bumper_crop without importing the tracking pipeline.
    crab = frame[max(0, int(bottom - 1.1 * face)):int(bottom + .1 * face),
                 max(0, int(left - .04 * width)):int(right + .04 * width)]
    para = frame[max(0, int(top - .25 * height)):int(bottom + .25 * height),
                 max(0, int(left - .25 * width)):int(right + .25 * width)]
    return crab, para


class Reader:
    """Load local checkpoints once and attach independent reads to each detection."""

    def __init__(self, roster: dict):
        self.roster = {c: [str(t) for t in roster[c] if t is not None]
                       for c in ("red", "blue")}
        self.teams = self.roster["red"] + self.roster["blue"]
        self.picture, self.embed, self.crab, self.para = _models()

    def enrich(self, frame_bgr, detections: list[dict]) -> None:
        height, width = frame_bgr.shape[:2]
        pictures, picture_rows = [], []
        crab_crops, para_crops, rows, colours, candidates = [], [], [], [], []
        for det in detections:
            det.update(embedding=[], crab_read=None, para_read=None)
            box = _clip(det["box"], width, height)
            if box is None:
                continue
            picture = self.picture(frame_bgr, box)
            if picture is not None:
                pictures.append(picture)
                picture_rows.append(det)

            bumper = det.get("bumper_box")
            if bumper is None:
                left, top, right, bottom = box
                # Parallax detects bumpers directly. Without a matched bumper,
                # Crabbots uses the bottom 45% of the robot box.
                bumper = (box if det["engine"] == "para" else
                          (left, bottom - .45 * (bottom - top), right, bottom))
            bumper = _clip(bumper, width, height)
            if bumper is None or bumper[3] - bumper[1] < 8 or not self.teams:
                continue
            colour = det.get("alliance")
            teams = self.roster.get(colour, self.teams)
            if not teams:
                continue
            crab, para = _crops(frame_bgr, bumper)
            crab_crops.append(crab)
            para_crops.append(para)
            rows.append(det)
            colours.append(colour)
            candidates.append([int(t) for t in teams])

        if pictures:
            for det, vector in zip(picture_rows, self.embed(pictures), strict=True):
                if all(map(math.isfinite, vector)):
                    det["embedding"] = vector.tolist()
        if not rows:
            return

        scores = self.crab.score_batch(crab_crops, candidates, colours)
        for det, teams, (probs, quality) in zip(rows, candidates, scores, strict=True):
            # v6 quality is absolute token likelihood, not roster posterior.
            if not .2 <= quality <= 1 or not all(map(math.isfinite, probs)):
                continue
            best = int(probs.argmax())
            confidence = float(probs[best])
            if 0 < confidence <= 1 and sum(p == confidence for p in probs) == 1:
                det["crab_read"] = [teams[best], confidence]

        reads = self.para.read(para_crops, [self.roster] * len(rows), colours)
        for det, result in zip(rows, reads, strict=True):
            if not result["abstain"] and result["team"] in self.teams and 0 < result["p"] <= 1:
                det["para_read"] = [int(result["team"]), float(result["p"])]
