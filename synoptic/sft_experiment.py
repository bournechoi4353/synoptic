"""Paired multi-event SFT training. Development footage only; never opens annotations."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F

from .sft import VideoFieldTransformer
from .sft_pilot import CURIE, HOPPER, SAN_DIEGO, load, matched_losses


def augment(rgb, matrices, generator):
    """One virtual camera and exposure per clip; preserve physical coordinates."""
    b, t, v, channels, h, w = rgb.shape
    device = rgb.device

    def jitter(*shape):
        return 2 * torch.rand(*shape, device=device, generator=generator) - 1

    # Field -> original pixels -> augmented pixels. Sample in the reverse direction.
    angle = .035 * jitter(b)
    zoom = 1.05 + .05 * jitter(b)
    c, s = angle.cos() * zoom, angle.sin() * zoom
    transform = torch.eye(3, device=device).repeat(b, 1, 1)
    transform[:, 0, 0], transform[:, 1, 1] = c, c
    transform[:, 0, 1], transform[:, 1, 0] = -s, s
    center = transform.new_tensor([(w-1)/2, (h-1)/2])
    transform[:, :2, 2] = center - transform[:, :2, :2] @ center + .06 * center * jitter(b, 2)
    norm = torch.diag(transform.new_tensor([2/w, 2/h, 1]))
    norm[:2, 2] = -norm[:2, :2] @ center
    inverse = norm @ torch.linalg.inv(transform) @ torch.linalg.inv(norm)
    grid = F.affine_grid(inverse[:, :2], (b, t*v*channels, h, w), align_corners=False)
    images = F.grid_sample(rgb.flatten(1, 3).float(), grid, align_corners=False).reshape_as(rgb)
    gain = 1 + .16 * jitter(b, 1, 1, 1, 1, 1) + .06 * jitter(b, 1, 1, 3, 1, 1)
    images = images * gain + 10 * jitter(b, 1, 1, 1, 1, 1)
    return images.round().clamp(0, 255).byte(), transform[:, None, None] @ matrices


def prepare(root, keys, xy, device, scale):
    data = {}
    for key in keys:
        rgb, matrix, labels, config = load(root, xy, key, full=True, antialias=True, scale=scale)
        if not any(labels) or any(len(phase) % 4 for phase in config["index"]):
            raise ValueError("need targets and phase-aligned clips")
        data[key] = (rgb.unflatten(0, (-1, 4)).to(device), matrix.to(device), labels, config)
        print(key, len(rgb), "frames", sum(map(len, labels)), "targets", flush=True)
    return data


def experiment(root, output, epochs=6, seeds=(42,), device="cuda", scale=1, fine=False,
               arms=("single", "multi", "camera")):
    if epochs < 1 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("need positive epochs and unique seeds")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    step = .25 if fine else .5
    xy = torch.cartesian_prod(torch.arange(step/2, 16.54, step), torch.arange(step/2, 8.07, step))
    data = prepare(root, (SAN_DIEGO, HOPPER, CURIE), xy, device, scale)
    grid = xy.to(device)
    perms = {n: torch.tensor(list(itertools.permutations(range(6), n)), device=device)
             for n in range(1, 7)}
    manifest = dict(epochs=epochs, seeds=seeds, torch=str(torch.__version__), validation=CURIE,
                    scale=scale, step=step, arms=arms,
                    code={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in Path(__file__).parent.glob("sft*.py")},
                    sources={k: dict(config=cfg, matrix=m.tolist(),
                                     labels_sha256=hashlib.sha256(json.dumps(labels).encode()).hexdigest())
                             for k, (_, m, labels, cfg) in data.items()})
    (output / "manifest.json").write_text(json.dumps(manifest))

    def trial(name, train_keys, warp, seed):
        if CURIE in train_keys:
            raise ValueError("validation event in training split")
        torch.manual_seed(seed)
        model = VideoFieldTransformer().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        camera = torch.Generator(device=device).manual_seed(seed)
        order = torch.Generator().manual_seed(seed)
        best = float("inf")

        def sweep(keys, update):
            model.train(update)
            values, outputs = [], []
            batches = []
            for key in keys:
                n = len(data[key][0])
                indices = torch.randperm(n, generator=order) if update else torch.arange(n)
                batches.extend((key, batch) for batch in indices.split(16))
            if update:
                batches = [batches[i] for i in torch.randperm(len(batches), generator=order)]
            with torch.set_grad_enabled(update):
                for key, batch in batches:
                    clips, matrix, labels, _ = data[key]
                    images = clips[batch]
                    matrices = matrix.expand(len(batch), 4, 1, 3, 3)
                    if update and warp:
                        images, matrices = augment(images, matrices, camera)
                    valid = torch.ones(matrices.shape[:3], dtype=torch.bool, device=device)
                    result = model(images, matrices, valid, grid)
                    targets = [row for i in batch.tolist() for row in labels[4*i:4*i+4]]
                    # Transfer only the support flags at target cells, not the entire field.
                    support = result["support"].flatten(0, 1)
                    padded = torch.tensor([r + [0]*(6-len(r)) for r in targets], device=device)
                    flags = support.gather(1, padded).tolist()
                    targets = [[c for c, ok in zip(row, mask) if ok] for row, mask in zip(targets, flags)]
                    losses = matched_losses(result["logits"], targets, [True]*len(grid), perms)
                    if not update:
                        outputs.append(result["logits"].flatten(0, 1).cpu())
                    if losses is None:
                        continue
                    if not torch.isfinite(losses).all():
                        raise ValueError("nonfinite loss")
                    if update:
                        optimizer.zero_grad()
                        losses.mean().backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                        optimizer.step()
                    values.append(losses.detach())
            if not values:
                raise ValueError("no supported training or validation targets")
            return torch.cat(values).mean().item(), outputs

        for epoch in range(1, epochs+1):
            train_loss, _ = sweep(train_keys, True)
            loss, outputs = sweep((CURIE,), False)
            row = dict(arm=name, seed=seed, epoch=epoch, online_nll=train_loss, validation_nll=loss)
            print(json.dumps(row), flush=True)
            with (output / "metrics.jsonl").open("a") as log:
                print(json.dumps(row), file=log)
            if loss < best:
                best = loss
                temp = output / "next.tmp"
                torch.save(dict(model=model.state_dict(), xy=xy, row=row, train=train_keys,
                                augmented=warp, logits=torch.cat(outputs)), temp)
                temp.replace(output / f"{name}-{seed}.pt")

    for seed in seeds:
        # Equal updates: repeat the single recording to match the two-event budget.
        for arm in arms:
            second = SAN_DIEGO if arm == "single" else HOPPER
            trial(arm, (SAN_DIEGO, second), arm == "camera", seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--scale", type=int, choices=(1, 2), default=1)
    parser.add_argument("--fine", action="store_true")
    parser.add_argument("--arms", nargs="+", choices=("single", "multi", "camera"),
                        default=["single", "multi", "camera"])
    args = parser.parse_args()
    experiment(**vars(args))
