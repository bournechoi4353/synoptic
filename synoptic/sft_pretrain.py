"""Train on Hopper, optionally adding the San Diego development recording."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .sft_archive import SCHEMA, SAN_DIEGO, eligible
from .sft_backbone import BumperPyramid, background_plate, obstruct, point_loss
from .sft_experiment import augment


def read_cache(path, center=False, dual=False):
    with np.load(path, allow_pickle=False) as cache:
        meta = json.loads(str(cache["meta"]))
        labels = json.loads(str(cache["labels"]))
        frames = cache["indices"]
        images = cache["images"]
    key = meta["key"]
    if (path.stem != key or not eligible(Path(key.split("_")[0]) / f"{key}.mp4")
            or meta["schema"] != SCHEMA or not labels or not np.all(np.diff(frames) > 0)
            or len(frames) != len(labels) or images.shape != (len(labels), 240, 640, 3)
            or images.dtype != np.uint8):
        raise ValueError(f"incompatible archive: {path}")
    targets = np.zeros((len(labels), 12 if dual else 6, 4), dtype=np.float32)
    for i, row in enumerate(labels):
        points = np.asarray(row)
        if (not 1 <= len(row) <= 6 or points.shape[1:] != (6,)
                or not np.isfinite(points).all() or not np.isin(points[:, 2], [0, 1]).all()
                or not ((points[:, 3] > 0) & (points[:, 3] <= 1)).all()):
            raise ValueError("invalid teacher targets")
        targets[i, :len(row)] = points[:, :4]
        if center or dual:
            if (points[:, 5] <= 0).any():
                raise ValueError("missing bumper height")
            start = 6 if dual else 0
            targets[i, start:start+len(row)] = points[:, :4]
            targets[i, start:start+len(row), 1] -= points[:, 5] / 2
    return torch.from_numpy(images).permute(0, 3, 1, 2), torch.from_numpy(targets), meta


def perspective(rgb, targets, tilt):
    """Vertical keystone warp about image center. tilt is fractional depth at bottom."""
    b, _, h, w = rgb.shape
    if tilt.shape != (b,) or not (tilt.abs() <= .2).all():
        raise ValueError("invalid camera tilt")
    scale = targets.new_tensor([w/2, h/2])
    center = scale - .5
    y, x = torch.meshgrid(torch.arange(h, device=rgb.device), torch.arange(w, device=rgb.device),
                          indexing="ij")
    grid = (torch.stack((x, y), -1) - center) / scale
    inverse = grid / (1 - tilt[:, None, None, None] * grid[..., 1:])
    images = torch.nn.functional.grid_sample(rgb.float(), inverse, align_corners=False)
    points = targets.clone()
    delta = targets[..., :2] - center
    points[..., :2] = center + delta / (1 + tilt[:, None, None] * delta[..., 1:] / scale[1])
    visible = ((targets[..., :2] >= 0) & (targets[..., :2] < 2*scale)).all(-1)
    points[..., 3].masked_fill_(~visible, 0)
    return images.round().clamp(0, 255).byte(), points

def lens_warp(rgb, targets, radial, zoom):
    """Virtual lens in isotropic pixel units, after cropping to the main panel.

    Invert r_out = zoom*r_in*(1 + radial*r_in**2) for image sampling.
    Bounds keep the mapping monotone throughout the source rectangle.
    """
    b, _, h, w = rgb.shape
    if (w < h or radial.shape != (b,) or zoom.shape != (b,)
            or not ((radial.abs() <= .1) & (zoom >= .9) & (zoom <= 1.15)).all()):
        raise ValueError("invalid lens parameters")
    half = targets.new_tensor([w/2, h/2])
    center = half - .5
    delta = (targets[..., :2] - center) / half[0]
    k = radial[:, None, None]
    points = targets.clone()
    factor = zoom[:, None, None] * (1 + k * delta.square().sum(-1, keepdim=True))
    points[..., :2] = center + half[0] * delta * factor
    # Do not bring points already lost to an earlier crop back into supervision.
    visible = ((targets[..., :2] >= 0) & (targets[..., :2] < 2*half)).all(-1)
    points[..., 3].masked_fill_(~visible, 0)
    y, x = torch.meshgrid(torch.arange(h, device=rgb.device), torch.arange(w, device=rgb.device),
                          indexing="ij")
    grid = (torch.stack((x, y), -1) - center) / half
    r2 = ((grid * half / half[0])**2).sum(-1)
    inverse = 1 / zoom[:, None, None]
    for _ in range(5):
        r = (r2 * inverse.square()).clamp_max(1 + (h/w)**2)
        inverse = 1 / (zoom[:, None, None] * (1 + k*r))
    images = torch.nn.functional.grid_sample(rgb.float(), grid * inverse[..., None], align_corners=False)
    return images.round().clamp(0, 255).byte(), points


def jitter(rgb, targets, generator, keystone=False, lens=False):
    # Passing identity to augment returns the image-space forward transform.
    b = len(rgb)
    identity = torch.eye(3, device=rgb.device).expand(b, 1, 1, 3, 3)
    # Keep paired frame and background under exactly the same camera and exposure.
    images, transform = augment(rgb.unflatten(1, (-1, 3)).unsqueeze(2), identity, generator)
    updated = targets.clone()
    coords = torch.nn.functional.pad(targets[..., :2], (0, 1), value=1)
    updated[..., :2] = (coords @ transform[:, 0, 0].transpose(1, 2))[..., :2]
    flip = torch.rand(b, device=rgb.device, generator=generator) < .5
    updated[..., 0] = torch.where(flip[:, None], rgb.shape[-1]-1-updated[..., 0], updated[..., 0])
    images = images.reshape_as(rgb)
    images = torch.where(flip[:, None, None, None], images.flip(-1), images)
    if keystone:
        tilt = .16 * torch.rand(b, device=rgb.device, generator=generator) - .08
        images, updated = perspective(images, updated, tilt)
    if lens:
        params = torch.rand((2, b), device=rgb.device, generator=generator)
        images, updated = lens_warp(images, updated, .16 * params[0] - .08, .95 + .12 * params[1])
    return images, updated


def broadcast(rgb, generator):
    """Vary gamma, saturation and blur independently of geometric jitter."""
    params = torch.rand((3, len(rgb), 1, 1, 1), generator=generator, device=rgb.device)
    image = (rgb.float()/255).pow(.7 + params[0] * .7)
    image = image.unflatten(1, (-1, 3))
    gray = image.mean(2, keepdim=True)
    image = (gray + (image-gray) * (.55 + .9*params[1, :, None])).reshape_as(rgb)
    smooth = torch.nn.functional.avg_pool2d(image, 3, 1, 1, count_include_pad=False)
    image = torch.lerp(image, smooth, params[2].square() * .8)
    return (image*255).round().clamp(0, 255).byte()


def vary_plate(images, generator):
    """Simulate stationary robots or weak recording summaries on training pairs."""
    frame, plate = images.chunk(2, 1)
    # One eighth without differences, one quarter with locally absorbed objects.
    mode = torch.rand((len(images), 1, 1, 1), device=images.device, generator=generator)
    patches = torch.rand((len(images), 1, 6, 16), device=images.device, generator=generator)
    patches = torch.nn.functional.interpolate(patches, frame.shape[-2:], mode="nearest")
    replace = (mode < .125) | ((mode < .375) & (patches < .25))
    return torch.cat((frame, torch.where(replace, frame, plate)), 1)


def split(directory, holdout=2, validation_keys=None, san_diego=False):
    files = sorted(directory.glob("*.npz"), key=lambda p: hashlib.sha256(p.name.encode()).digest())
    extra = directory / f"{SAN_DIEGO}.npz"
    if san_diego and not extra.is_file():
        raise ValueError("missing San Diego development cache")
    files = [p for p in files if p != extra]
    additional = [extra] if san_diego else []
    if validation_keys is not None:
        keys = set(validation_keys)
        validation = [p for p in files if p.stem in keys]
        if not keys or len(validation) != len(keys) or len(validation) == len(files):
            raise ValueError("missing or invalid fixed validation split")
        return [p for p in files if p.stem not in keys] + additional, validation
    if not 1 <= holdout < len(files):
        raise ValueError("need disjoint training and validation recordings")
    return files[holdout:] + additional, files[:holdout]


def load_teachers(paths, manifest, device):
    """Only permit frozen teachers with exactly the student's evidence split."""
    teachers, hashes = [], []
    for path in paths:
        source = json.loads(path.with_name("manifest.json").read_bytes())
        if (any(sorted(source[k]) != sorted(manifest[k]) for k in ("training", "validation"))
                or source["sources"] != manifest["sources"]):
            raise ValueError("teacher training, validation or input fingerprints differ")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in hashes:
            raise ValueError("duplicate teacher checkpoint")
        teacher = BumperPyramid.restore(path, device)
        if teacher.center or teacher.dual or teacher.stride != manifest["architecture"]["stride"]:
            raise ValueError("teacher requires matching stride and bottom anchors")
        teachers.append(teacher.requires_grad_(False).to(memory_format=torch.channels_last))
        hashes.append(digest)
    if teachers:
        manifest["teacher_sha256"] = hashes
    return teachers


def spatial_kl(logits, consensus, targets, stride):
    """Distill only color planes with supported targets, never a missing alliance."""
    colors = torch.arange(2, device=targets.device)
    x, y, color, weight = targets.unbind(-1)
    supported = ((weight > 0) & (x >= 0) & (y >= 0) &
                 (x < logits.shape[-1]*stride) & (y < logits.shape[-2]*stride))
    valid = ((color[..., None] == colors) & supported[..., None]).any(1)
    logp = logits.flatten(2).log_softmax(-1)
    logq = consensus.detach().flatten(2).log_softmax(-1)
    divergence = (logq.exp() * (logq - logp)).sum(-1)
    return divergence[valid].sum() / valid.sum().clamp_min(1)


def train(directory, output, epochs=8, batch=24, device="cuda", seed=42, holdout=2,
          validation_keys=None, san_diego=False, keystone=False, stride=4, context=False, lens=False,
          san_diego_per_batch=0, detail=False, mixer="residual", center=False,
          exchange=False, photometric=False, dino=None, guided=False, dino_layers=(), dual=False,
          foreground=False, haar=False, plate_gate=False, vary_background=False, teachers=(),
          posts=False):
    if epochs < 1 or batch < 1:
        raise ValueError("invalid training budget")
    if (vary_background or plate_gate) and not foreground:
        raise ValueError("plate gate and background variation require --foreground")
    if teachers and (not foreground or center or dual or vary_background):
        raise ValueError("distillation requires bottom anchors and an unmodified foreground plate")
    if not 0 <= san_diego_per_batch <= batch or (san_diego_per_batch and not san_diego):
        raise ValueError("San Diego mixing requires --san-diego and at most one extra batch")
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    training, validation = split(directory, holdout, validation_keys, san_diego)
    architecture = dict(stride=stride, context=context)
    if haar:
        architecture["haar"] = True
    if foreground:
        architecture["foreground"] = True
    if plate_gate:
        architecture["plate_gate"] = True
    if dual:
        architecture["dual"] = True
    if dino_layers:
        if dino is None:
            raise ValueError("--dino-layers requires --dino")
        architecture["dino_layers"] = list(dino_layers)
    if exchange:
        architecture["exchange"] = True
    if guided:
        architecture["guided"] = True
    if center:
        architecture["center"] = True
    if detail:
        architecture["detail"] = True
    if mixer != "residual":
        architecture["mixer"] = mixer
    foundation = None
    if dino is not None:
        from transformers import Dinov2WithRegistersModel
        digest = hashlib.sha256((dino / "model.safetensors").read_bytes()).hexdigest()
        config = json.loads((dino / "config.json").read_bytes())
        if config.get("model_type") != "dinov2_with_registers":
            raise ValueError("expected DINOv2 with registers")
        foundation, info = Dinov2WithRegistersModel.from_pretrained(
            str(dino), local_files_only=True, use_safetensors=True, output_loading_info=True)
        if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError("incomplete or incompatible DINOv2 weights")
        architecture["dino_config"] = foundation.config.to_dict()
    model = BumperPyramid(**architecture)
    if foundation is not None:
        model.patches.encoder.load_state_dict(foundation.state_dict())
        del foundation
    model.to(device, memory_format=torch.channels_last)
    if output.exists():
        raise FileExistsError(output)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.0001)
    sources, fingerprints = {}, set()
    for path in training + validation:
        with np.load(path, allow_pickle=False) as cache:
            meta = json.loads(str(cache["meta"]))
        if meta["sha256"] in fingerprints:
            raise ValueError("duplicate video in cache")
        fingerprints.add(meta["sha256"])
        sources[path.name] = meta
    manifest = dict(training=[p.name for p in training], validation=[p.name for p in validation],
                    sources=sources, seed=seed, batch=batch, epochs=epochs, torch=str(torch.__version__),
                    keystone=keystone, lens=lens, san_diego=san_diego, architecture=architecture,
                    san_diego_per_batch=san_diego_per_batch, photometric=photometric,
                    parameters=sum(p.numel() for p in model.parameters()),
                    code={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in Path(__file__).parent.glob("sft*.py")})
    if vary_background:
        manifest["vary_background"] = True
    if posts:
        manifest["posts"] = True
    if dino is not None:
        manifest["foundation_sha256"] = digest
    frozen = load_teachers(teachers, manifest, device)
    output.mkdir(parents=True, exist_ok=False)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(len(training), "train", len(validation), "validation", manifest["parameters"], "parameters",
          flush=True)
    start = time.monotonic()
    exposure = torch.Generator(device=device).manual_seed(seed + 1)
    variation = torch.Generator(device=device).manual_seed(seed + 2)
    obstruction = torch.Generator(device=device).manual_seed(seed + 3)
    plates = {}

    def recording(path):
        rgb, targets, meta = read_cache(path, center, dual)
        if meta != sources[path.name]:
            raise ValueError("source changed")
        if foreground and path not in plates:
            plates[path] = background_plate(rgb.to(device)).cpu()
        return rgb, targets

    # Retain every Hopper batch, but mix in the second event instead of
    # training on a separate block of correlated frames from one recording.
    if san_diego_per_batch:
        extra = directory / f"{SAN_DIEGO}.npz"
        training.remove(extra)
        extra_rgb, extra_points = recording(extra)
        sampler = torch.Generator().manual_seed(seed)

    def sweep(paths, update):
        model.train(update)
        total = 0.
        frames = 0
        for i in torch.randperm(len(paths)) if update else range(len(paths)):
            if (output / "STOP").exists():
                raise RuntimeError("stop requested")
            path = paths[i]
            rgb, targets = recording(path)
            indices = torch.randperm(len(rgb)) if update else torch.arange(len(rgb))
            for ids in indices.split(batch):
                images, points = rgb[ids], targets[ids]
                if foreground:
                    images = torch.cat((images, plates[path].expand_as(images)), 1)
                if update and san_diego_per_batch:
                    draws = torch.randint(len(extra_rgb), (san_diego_per_batch,), generator=sampler)
                    sampled = extra_rgb[draws]
                    if foreground:
                        sampled = torch.cat((sampled, plates[extra].expand_as(sampled)), 1)
                    images = torch.cat((images, sampled))
                    points = torch.cat((points, extra_points[draws]))
                images, points = images.to(device), points.to(device)
                if update:
                    images, points = jitter(images, points, generator, keystone, lens)
                    if photometric:
                        images = broadcast(images, exposure)
                    if vary_background:
                        images = vary_plate(images, variation)
                    if posts:
                        images = obstruct(images, obstruction)
                with torch.set_grad_enabled(update):
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                        background = images[:, 3:] if foreground else None
                        inputs = images[:, :3].contiguous(memory_format=torch.channels_last)
                        logits = model(inputs, anchors=dual, background=background)
                        if update and frozen:
                            consensus = sum(t(inputs, background=background) for t in frozen) / len(frozen)
                    losses = [point_loss(scores, labels, stride)
                              for scores, labels in zip(logits.split(2, 1), points.split(6, 1))]
                    supported = [v for v in losses if v is not None]
                    if not supported:
                        continue
                    loss = sum(supported) / len(supported)
                    nll = loss.detach()
                    if update and frozen:
                        loss = loss + spatial_kl(logits, consensus, points, stride)
                    if not torch.isfinite(loss):
                        raise ValueError("nonfinite spatial loss")
                    if update:
                        optimizer.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                        optimizer.step()
                total += nll.item() * len(images)
                frames += len(images)
        if not frames:
            raise ValueError("no supported targets")
        return total/frames, frames

    best = float("inf")
    for epoch in range(epochs + 1):
        loss, count = sweep(training, True) if epoch else (None, 0)
        val, val_count = sweep(validation, False)
        row = dict(epoch=epoch, train_nll=loss, validation_nll=val, train_frames=count,
                   validation_frames=val_count, seconds=round(time.monotonic()-start, 1))
        print(json.dumps(row), flush=True)
        with (output / "metrics.jsonl").open("a") as log:
            print(json.dumps(row), file=log)
        if epoch:
            schedule.step()
            checkpoint = dict(model=model.state_dict(), row=row, optimizer=optimizer.state_dict(),
                              schedule=schedule.state_dict(), seed=seed, architecture=architecture)
            for name in (["best", "latest"] if val < best else ["latest"]):
                torch.save(checkpoint, output / "checkpoint.tmp")
                (output / "checkpoint.tmp").replace(output / f"{name}.pt")
            best = min(best, val)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stride", type=int, choices=(2, 4), default=4)
    parser.add_argument("--context", action="store_true")
    parser.add_argument("--detail", action="store_true", help="fuse stem features into a stride-two head")
    parser.add_argument("--center", action="store_true", help="target the middle of each teacher box")
    parser.add_argument("--dual", action="store_true", help="train bottom and center specialists jointly")
    parser.add_argument("--foreground", action="store_true", help="add a recording-relative foreground stem")
    parser.add_argument("--haar", action="store_true", help="add a subpixel edge specialist")
    parser.add_argument("--plate-gate", action="store_true", help="learn local foreground reliability")
    parser.add_argument("--vary-background", action="store_true", help="train under partial reference loss")
    parser.add_argument("--posts", action="store_true", help="train with synthetic vertical obstructions")
    parser.add_argument("--teachers", type=Path, nargs="+", default=(),
                        help="distill frozen bottom-anchor consensus on the identical training split")
    parser.add_argument("--exchange", action="store_true", help="add a second high-low feature exchange")
    parser.add_argument("--dino", type=Path, help="local DINOv2 with registers safetensors directory")
    parser.add_argument("--dino-layers", nargs="+", type=int, default=(),
                        help="also fuse intermediate DINO block outputs (one-based, excluding final)")
    parser.add_argument("--guided", action="store_true", help="learn high-resolution feature alignment")
    parser.add_argument("--photometric", action="store_true", help="vary gamma, saturation and blur")
    parser.add_argument("--mixer", choices=("residual", "wide", "axial", "strip"), default="residual")
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--holdout", type=int, default=2)
    parser.add_argument("--validation-keys", nargs="+")
    parser.add_argument("--san-diego", action="store_true")
    parser.add_argument("--san-diego-per-batch", type=int, default=0,
                        help="append N random San Diego frames per Hopper update instead of a separate pass")
    parser.add_argument("--keystone", action="store_true")
    parser.add_argument("--lens", action="store_true")
    train(**vars(parser.parse_args()))
