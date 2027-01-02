"""Offline proposal recall on the five annotated Curie robots. No teacher inference."""

import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import torch

from .sft_backbone import BumperPyramid, background_plate
from .sft_pilot import load, CURIE


def peaks(scores, xy, separation=.6, cap=6, *, color_cap=None, refine=False):
    """Nonmaximum suppression in meters. These are candidates, not observations."""
    if (scores.ndim != 3 or scores.shape[1:] != (len(xy), 2)
            or torch.isnan(scores).any() or scores.isposinf().any()):
        raise ValueError("invalid field scores")
    remaining = scores
    counts = scores.new_zeros((len(scores), 2))
    output = []
    for _ in range(cap):
        values, colors = remaining.max(-1)
        confidence, indices = values.max(1)
        locations = xy[indices]
        color = colors.gather(1, indices[:, None])
        if refine:
            distance = (xy[None] - locations[:, None]).square().sum(-1)
            # Use local same-color mass, not a distant peak or suppressed evidence.
            nearby = remaining.gather(2, color[:, None].expand(-1, len(xy), 1)).squeeze(2)
            nearby = nearby.masked_fill(distance > .375**2, -torch.inf)
            weights = nearby.softmax(-1).nan_to_num()
            locations = weights @ xy
        output.append(torch.cat((locations, color, confidence[:, None]), dim=-1))
        close = (xy[None] - locations[:, None]).square().sum(-1) < separation**2
        remaining = remaining.masked_fill(close[..., None], -torch.inf)
        if color_cap is not None:
            counts.scatter_add_(1, color, confidence.isfinite()[:, None].to(counts))
            remaining = remaining.masked_fill(counts[:, None] >= color_cap, -torch.inf)
    return [[row for row in frame if row[-1] != -float("inf")]
            for frame in torch.stack(output, 1).tolist()]


@torch.no_grad()
def predict(root, checkpoint, device="cuda"):
    model = BumperPyramid.restore(checkpoint, device)
    if model.center or model.dual:
        raise ValueError("box center checkpoint requires sft_registration --boxes")
    xy = torch.cartesian_prod(torch.arange(.0625, 16.54, .125), torch.arange(.0625, 8.07, .125))
    rgb, matrix, _, config = load(root, xy, CURIE, full=True, antialias=True, scale=2, teachers=False)
    grid = xy.to(device)
    matrix = matrix.to(device)
    rows = []
    plate = background_plate(rgb[:, 0]).to(device) if model.foreground is not None else None
    for batch in rgb[:, 0].split(24):
        scores = model.field_scores(batch.to(device), matrix.expand(len(batch), 3, 3), grid,
                                    background=plate)
        rows.extend(peaks(scores, grid))
    return config, rows


def score(config, rows, match_file, labels):
    return score_match(config, rows, json.loads(match_file.read_bytes()), labels)

def score_match(config, rows, match, labels):
    from .contract import verify_video
    from .evaluate import assign
    from .video_benchmark import reference

    if match["match_key"] != config["key"] or match["alliances"] != config["roster"]:
        raise ValueError("validation recording mismatch")
    verify_video(match, dict(fingerprint=config["video"], fps=config["fps"]))
    frames = sum(config["index"], [])
    if frames != sorted(set(frames)) or len(frames) != len(rows):
        raise ValueError("invalid frame grid")
    refs = reference(match, sorted(labels.glob("*.json")), frames)
    counts = Counter()
    for frame, candidates in zip(frames, rows):
        if frame not in refs:
            continue
        predictions = [SimpleNamespace(x_m=x, y_m=y) for x, y, _, _ in candidates]
        counts["visible"] += len(refs[frame])
        counts["proposals"] += len(predictions)
        for radius in (.25, .5, 1.):
            counts[str(radius)] += len(assign(refs[frame], predictions, radius))
    return dict(counts)


def evaluate(root, checkpoint, output):
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    config, rows = predict(root, checkpoint)
    counts = score(config, rows, root / f"matches/{CURIE}.json", root / "local/cur/truth")
    output.write_text(json.dumps(dict(config=config, predictions=rows, counts=counts)))
    print(json.dumps(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    evaluate(**vars(parser.parse_args()))
