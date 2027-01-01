"""Offline Curie QM8 main-view distillation pilot. No annotations or event writes."""

import argparse
import itertools
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from .sft import VideoFieldTransformer


def consensus(rows):
    """Greedy one-to-one pairs, not labels for the remaining slots."""
    def candidates(engine):
        return [r for r in rows if r["engine"] == engine and r["camera"] == "main"
                and r["score"] >= .55 and r["alliance"] in ("red", "blue")]

    para, crab = candidates("para"), candidates("crab")
    pairs = [(math.hypot(a["x"] - b["x"], a["y"] - b["y"]), i, j)
             for i, a in enumerate(para) for j, b in enumerate(crab)
             if a["alliance"] == b["alliance"]]
    used, points = set(), []
    for distance, i, j in sorted(pairs):
        if not distance <= .45 or ("p", i) in used or ("c", j) in used:
            continue
        point = (para[i]["x"], para[i]["y"])
        if any(math.dist(point, p) < .6 for p in points):
            continue
        points.append(point)
        used.update([("p", i), ("c", j)])
    return points[:6]


def partial_loss(result, targets):
    """Minimum distinct-slot NLL per frame; unmatched slots have no target."""
    scores = result["logits"].flatten(0, 1).log_softmax(-1)
    losses = []
    if len(targets) != len(scores):
        raise ValueError("one target list required per frame")
    for frame, supported, cells in zip(scores, result["support"].flatten(0, 1), targets):
        cells = sorted(set(c for c in cells if supported[c]))
        if not cells:
            continue
        assignments = list(itertools.permutations(range(6), len(cells)))
        costs = -frame[torch.tensor(assignments, device=frame.device), cells]
        losses.append(costs.sum(-1).min() / len(cells))
    return torch.stack(losses).mean() if losses else None


CURIE = "2026cur_qm8"
SAN_DIEGO = "2026casnd_qm14"
HOPPER = "2026hop_qm45"


def load(root, xy, key=CURIE, full=False, *, antialias=False, scale=1, teachers=True, raw_crop=False):
    from .models import sha256
    from .video_front import _layout

    if key not in (CURIE, SAN_DIEGO, HOPPER):
        raise ValueError("not a pilot development match")
    cache = root / "vday" / key
    config = json.loads((cache / "10.cfg").read_bytes())
    video = root.parent / "crabbotsAI/frctrack_data/videos/2026" / key.split("_")[0] / f"{key}.mp4"
    if sha256(video) != config["sha256"] or config["key"] != key:
        raise ValueError("video/cache mismatch")
    base = root / "auto5" if key == CURIE else root / "paired" / key / "para"
    size, views = _layout(base / "calibrations")
    view, camera = views["main"]
    if camera["mode"] != "pinhole":
        raise ValueError("pilot requires pinhole main view")
    x, y, w, h = view["crop"]
    rotation = cv2.Rodrigues(np.array(camera["rvec"]))[0]
    pose = np.column_stack((rotation[:, :2], camera["tvec"]))
    # OpenCV resize uses pixel centers, not corner coordinates.
    if scale not in (1, 2):
        raise ValueError("expected scale 1 or 2")
    resolution = (320 * scale, 120 * scale)
    sx, sy = resolution[0] / w, resolution[1] / h
    resize = np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1]])
    matrix = torch.tensor(resize @ camera["K"] @ pose, dtype=torch.float32)
    maps = None
    if raw_crop:
        # Distorted pixels do not have a pinhole ground-plane matrix.
        matrix = None
    elif any(camera["D"]):
        k = np.array(camera["K"])
        maps = cv2.initUndistortRectifyMap(k, np.array(camera["D"]), None, resize @ k,
                                          resolution, cv2.CV_32FC1)
    phases = config["index"] if full else config["index"][:1]
    if ([len(a) for a in phases] != ([200, 1400] if full else [200])
            or any(abs(b-a-config["fps"]/10) >= 1 for a in phases for a,b in zip(a,a[1:]))):
        raise ValueError("expected 10 Hz phase indices")
    indices = list(itertools.chain.from_iterable(phases))
    frames, labels = [], []
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, indices[0]):
            raise ValueError("cannot seek to auto")
        for i in indices:
            while cap.get(cv2.CAP_PROP_POS_FRAMES) < i:
                if not cap.grab():
                    raise ValueError("truncated clip")
            ok, frame = cap.read()
            if not ok or frame.shape[1::-1] != size or cap.get(cv2.CAP_PROP_POS_FRAMES) != i+1:
                raise ValueError(f"invalid source frame {i}")
            crop = frame[y:y+h, x:x+w]
            for left, top, width, height in view.get("masks", ()):
                crop[top:top+height, left:left+width] = 0
            if maps is not None and antialias:
                kernel = 1 + 4 // scale
                crop = cv2.blur(crop, (kernel, kernel))
            if maps is None:
                crop = cv2.resize(crop, resolution, interpolation=cv2.INTER_AREA)
            else:
                crop = cv2.remap(crop, *maps, cv2.INTER_LINEAR)
            frames.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            cells = []
            if not teachers:
                continue
            for point in consensus(json.loads((cache / f"{i}.json").read_bytes())):
                distance, cell = (xy - torch.tensor(point)).norm(dim=1).min(0)
                if distance <= .36:
                    cells.append(cell.item())
            labels.append(cells)
    finally:
        cap.release()
    rgb = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).unsqueeze(1)
    return rgb, matrix, labels, config


def train(root, output, epochs):
    if epochs < 1 or output.exists():
        raise ValueError("need positive epochs and a new output directory")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    xy = torch.cartesian_prod(torch.arange(.25, 16.54, .5), torch.arange(.25, 8.07, .5))
    rgb, matrix, labels, config = load(root, xy)
    model = VideoFieldTransformer()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    output.mkdir(parents=True, exist_ok=False)
    train_starts, validation = list(range(0, 160, 4)), list(range(168, 200, 4))

    def run(starts, update):
        model.train(update)
        values = []
        with torch.set_grad_enabled(update):
            for i in starts:
                result = model(rgb[None, i:i+4], matrix.expand(1, 4, 1, 3, 3),
                               torch.ones(1, 4, 1, dtype=torch.bool), xy)
                loss = partial_loss(result, labels[i:i+4])
                if loss is None:
                    continue
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite objective")
                if update:
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                values.append(loss.item())
        if not values:
            raise ValueError("no supported consensus targets")
        return sum(values) / len(values)

    history = []
    for epoch in range(epochs + 1):
        if epoch:
            run([train_starts[i] for i in torch.randperm(len(train_starts))], True)
        row = dict(epoch=epoch, train_nll=run(train_starts, False),
                   later_clip_nll=run(validation, False))
        print(json.dumps(row), flush=True)
        history.append(row)
    torch.save(dict(model=model.state_dict(), xy=xy, matrix=matrix, config=config,
                    labels=labels, history=history), output / "pilot.pt")
    (output / "metrics.json").write_text(json.dumps(history, indent=2))


def matched_losses(logits, labels, support, permutations):
    """Batch the same partial assignment objective by number of visible targets."""
    groups = {}
    if len(labels) != logits.shape[0] * logits.shape[1]:
        raise ValueError("one target list required per frame")
    for i, row in enumerate(labels):
        visible = support[i] if isinstance(support[0], list) else support
        cells = sorted({c for c in row if visible[c]})
        if cells:
            groups.setdefault(len(cells), []).append((i, cells))
    scores = logits.flatten(0, 1).log_softmax(-1)
    losses = []
    for count, rows in groups.items():
        indices, cells = zip(*rows)
        targets = torch.tensor(cells, device=scores.device)
        costs = -scores[list(indices)].gather(2, targets[:, None].expand(-1, 6, -1))
        losses.append(costs[:, permutations[count], list(range(count))].sum(-1).min(-1).values / count)
    return torch.cat(losses) if losses else None


def cross_event(root, output, epochs, device="cuda"):
    """Train on both Curie phases, evaluate only on San Diego. Fixed four-frame clips."""
    if epochs < 1:
        raise ValueError("need positive epochs")
    torch.manual_seed(42)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model = VideoFieldTransformer().to(device)
    output.mkdir(parents=True, exist_ok=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    xy = torch.cartesian_prod(torch.arange(.25, 16.54, .5), torch.arange(.25, 8.07, .5))
    permutations = {n: torch.tensor(list(itertools.permutations(range(6), n)), device=device)
                    for n in range(1, 7)}
    grid = xy.to(device)
    data, sources = {}, {}
    for key in (CURIE, SAN_DIEGO):
        rgb, matrix, labels, config = load(root, xy, key, full=True)
        clips = rgb.unflatten(0, (-1, 4)).to(device)
        # One fixed calibration per recording; coverage is independent of the image.
        with torch.no_grad():
            support = model(clips[:1], matrix.expand(1, 4, 1, 3, 3),
                            torch.ones(1, 4, 1, dtype=torch.bool, device=device), grid)["support"]
        data[key] = clips, matrix.to(device), labels, support[0, 0].tolist()
        sources[key] = dict(config=config, matrix=matrix, labels=labels)
        print(key, len(clips), "clips,", sum(map(len, labels)), "targets", flush=True)

    def run(key, update=False):
        clips, matrix, labels, support = data[key]
        order = torch.randperm(len(clips)) if update else torch.arange(len(clips))
        model.train(update)
        values = []
        with torch.set_grad_enabled(update):
            for batch in order.split(16):
                n = len(batch)
                result = model(clips[batch], matrix.expand(n, 4, 1, 3, 3),
                               torch.ones(n, 4, 1, dtype=torch.bool, device=device), grid)
                targets = [row for i in batch.tolist() for row in labels[i*4:i*4+4]]
                losses = matched_losses(result["logits"], targets, support, permutations)
                if losses is None:
                    continue
                if not torch.isfinite(losses).all():
                    raise ValueError("nonfinite losses")
                if update:
                    optimizer.zero_grad()
                    losses.mean().backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                values.append(losses.detach())
        if not values:
            raise ValueError(f"no supported targets for {key}")
        return torch.cat(values).mean().item()

    history = []
    for epoch in range(epochs + 1):
        if epoch:
            run(CURIE, True)
        row = dict(epoch=epoch, curie_nll=run(CURIE), san_diego_nll=run(SAN_DIEGO))
        history.append(row)
        print(json.dumps(row), flush=True)
        (output / "metrics.json").write_text(json.dumps(history, indent=2))
        if epoch:
            torch.save(dict(model=model.state_dict(), xy=xy, sources=sources, history=history),
                       output / f"epoch-{epoch}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--cross-event-cuda", action="store_true")
    args = parser.parse_args()
    runner = cross_event if args.cross_event_cuda else train
    runner(args.root, args.output, args.epochs)
