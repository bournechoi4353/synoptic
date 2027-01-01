"""Offline only: compare anonymous Curie proposals to the visible development references."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch


def proposals(logits, xy, separation=.6):
    """Rank cells by strongest slot and suppress nearby peaks, at most six.

    This measures proposal recall, not object counts or stable identities.
    """
    if (logits.ndim != 3 or logits.shape[1:] != (6, len(xy)+1)
            or not torch.isfinite(logits).all() or not torch.isfinite(xy).all()):
        raise ValueError("invalid prediction grid")
    probabilities = logits.softmax(-1)
    cells = probabilities[..., :-1]
    confident = cells > probabilities[..., -1:]
    scores = cells.masked_fill(~confident, 0).amax(1)
    locations = xy.tolist()
    for row in scores:
        chosen = []
        for i in row.argsort(descending=True).tolist():
            if row[i] <= 0:
                break
            if all(math.dist(locations[i], p) >= separation for p in chosen):
                chosen.append(locations[i])
            if len(chosen) == 6:
                break
        yield [SimpleNamespace(x_m=x, y_m=y, team=None) for x, y in chosen]


def evaluate(directory, match_file, labels):
    from .contract import verify_video
    from .evaluate import assign
    from .video_benchmark import reference

    torch.set_num_threads(2)
    manifest = json.loads((directory / "manifest.json").read_bytes())
    key = manifest["validation"]
    config = manifest["sources"][key]["config"]
    match = json.loads(match_file.read_bytes())
    if key != match["match_key"] or config["key"] != key or match["alliances"] != config["roster"]:
        raise ValueError("mismatched validation recording")
    verify_video(match, dict(fingerprint=config["video"], fps=config["fps"]))
    frames = sum(config["index"], [])
    if frames != sorted(set(frames)):
        raise ValueError("duplicate or disordered frames")
    refs = reference(match, sorted(labels.glob("*.json")), frames)
    results = []
    for path in sorted(directory.glob("*.pt")):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (len(checkpoint["logits"]) != len(frames)
                or any(k.split("_")[0] == match["event_key"] for k in checkpoint["train"])):
            raise ValueError("invalid validation split or frame count")
        counts = Counter()
        for frame, predictions in zip(frames, proposals(checkpoint["logits"], checkpoint["xy"])):
            if frame not in refs:
                continue
            counts["visible"] += len(refs[frame])
            counts["proposals"] += len(predictions)
            for radius in (.5, 1.):
                counts[str(radius)] += len(assign(refs[frame], predictions, radius))
        results.append({**checkpoint["row"], **counts})
    if not results:
        raise ValueError("no checkpoints")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("match_file", type=Path)
    parser.add_argument("labels", type=Path)
    print(json.dumps(evaluate(**vars(parser.parse_args())), indent=2))
