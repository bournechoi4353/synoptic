"""Replay main camera registrations on frozen logits for development recordings."""

import argparse
from bisect import bisect_right
import hashlib
import json
from math import log
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .sft_backbone import BumperPyramid, background_plate, obstruct
from .sft_localize import peaks, score_match
from .sft_pilot import CURIE, HOPPER, SAN_DIEGO, load


def reference_pixels(camera, xy, offset, height=0.):
    """Invert the near-bumper to center correction before applying radial distortion."""
    rotation = cv2.Rodrigues(np.asarray(camera["rvec"], float))[0]
    translation = np.asarray(camera["tvec"], float).reshape(3)
    origin = (-rotation.T @ translation)[:2]
    delta = xy - origin
    distance = np.linalg.norm(delta, axis=1)
    floor = xy - offset * delta / np.maximum(distance[:, None], 1e-9)
    xyz = np.column_stack((floor, np.full(len(floor), height)))
    rays = xyz @ rotation.T + translation
    norm = rays[:, :2] / np.maximum(rays[:, 2:], 1e-9)
    r2 = (norm ** 2).sum(axis=1)
    k1, k2 = camera["k1"], camera.get("k2", 0.)
    factor = 1 + k1 * r2 + k2 * r2**2
    pixels = norm * (camera["f"] * factor[:, None]) + [camera["cx"], camera["cy"]]
    roots = np.roots([5*k2, 3*k1, 1])
    limit = min((r.real for r in roots if abs(r.imag) < 1e-12 and r.real > 0),
                default=float("inf"))
    valid = (rays[:, 2] > 0) & (distance >= offset) & (r2 < limit)
    pixels[~valid] = np.nan
    return np.column_stack((pixels, np.ones(len(xy))))


def bumper_pixels(camera, xy, clearance, center=False):
    """Expected box bottom-center for a 90 cm square bumper at unknown yaw.

    Approximate a uniform yaw by four rotations over one symmetry interval.
    Project the bottom rim; x is the midpoint of the silhouette, not the
    x coordinate of the closest corner. Require valid rays for all corners.
    """
    if not 0 <= clearance <= .15:
        raise ValueError("invalid bumper clearance")
    angles = np.arange(16).reshape(4, 4).T * np.pi / 8
    corners = np.stack((np.cos(angles), np.sin(angles)), -1) * (.45 * np.sqrt(2))
    points = xy[:, None, None, :] + corners
    uv = reference_pixels(camera, points.reshape(-1, 2), 0., clearance).reshape(-1, 4, 4, 3)
    left, right = uv[..., 0].min(2), uv[..., 0].max(2)
    bottom = uv[..., 1].max(2)
    if center:
        # Top and bottom silhouettes generally come from different corners.
        top = reference_pixels(camera, points.reshape(-1, 2), 0., clearance + .15).reshape(uv.shape)
        left = np.minimum(left, top[..., 0].min(2))
        right = np.maximum(right, top[..., 0].max(2))
        bottom = (bottom + top[..., 1].min(2)) / 2
    return np.column_stack((((left + right) / 2).mean(1), bottom.mean(1), np.ones(len(xy))))


def registered_grid(record, frames, xy, offset, stride=4, rectify=None, *, clearance=None, center=False):
    """Return frame-specific feature coordinates, NaN for missing support."""
    if record["space"] != "field" or not 0 <= offset <= 1 or stride not in (2, 4):
        raise ValueError("expected field calibration and physical bumper offset")
    if clearance is not None and offset:
        raise ValueError("box projection already includes the bumper offset")
    refs = {r["name"]: (reference_pixels(r["camera"], xy, offset) if clearance is None
                        else bumper_pixels(r["camera"], xy, clearance, center))
            for r in record["references"]}
    regs = sorted(record["registrations"], key=lambda r: r["frame"])
    keys = [r["frame"] for r in regs]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("missing or ambiguous registration")
    cache = {-1: np.full((len(xy), 2), np.nan, dtype=np.float32)}
    for frame in frames:
        i = bisect_right(keys, frame) - 1
        if i not in cache:
            reg = regs[i]
            # M maps broadcast pixels to the registered reference, not vice versa.
            p = refs[reg["ref"]] @ np.linalg.inv(reg["M"]).T
            with np.errstate(invalid="ignore", divide="ignore"):
                uv = p[:, :2] / p[:, 2:]
            if rectify is not None and any(rectify["D"]):
                # The loader undistorts these development crops before inference.
                k = np.asarray(rectify["K"], float)
                d = np.asarray(rectify["D"], float)
                valid = ((uv >= 0) & (uv < [1280, 469])).all(axis=1)
                uv[~valid] = np.nan
                if valid.any():
                    uv[valid] = cv2.undistortPoints(uv[valid], k, d, P=k).reshape(-1, 2)
            scaled = (uv + .5) * [640/1280, 240/469] - .5
            cache[i] = (scaled / stride).astype(np.float32)
        yield cache[i]


def sample(spatial, pixels):
    size = spatial.new_tensor(spatial.shape[-2:][::-1])
    valid = ((pixels >= 0) & (pixels <= size - 1)).all(-1)
    coords = (2 * pixels + 1) / size - 1
    coords = coords.masked_fill(~valid[..., None], 0)
    scores = F.grid_sample(spatial, coords[:, None], padding_mode="border", align_corners=False)
    return scores[:, :, 0].transpose(1, 2).masked_fill(~valid[..., None], -torch.inf)


def half_meter_mass(scores, ny):
    """Log mass in a 0.5 m disk on the 12.5 cm field lattice, by color."""
    if scores.ndim != 3 or scores.shape[2] != 2 or ny < 1 or scores.shape[1] % ny:
        raise ValueError("invalid half-meter grid")
    axis = torch.arange(-4, 5, device=scores.device).square()
    disk = (axis[:, None] + axis <= 16).to(scores).expand(2, 1, 9, 9)
    values = scores.transpose(1, 2).reshape(len(scores), 2, -1, ny)
    mass = F.conv2d(values.exp(), disk, padding=4, groups=2)
    return mass.log().flatten(2).transpose(1, 2).masked_fill(scores.isneginf(), -torch.inf)


def local_maxima(scores, ny, radius=2):
    """Only allow genuine peaks; NMS alone can repeatedly select a broad shoulder."""
    if (scores.ndim != 3 or scores.shape[2] != 2 or ny < 1
            or scores.shape[1] % ny or radius < 1):
        raise ValueError("invalid local peak grid")
    field = scores.transpose(1, 2).reshape(len(scores), 2, -1, ny)
    best = F.max_pool2d(field, 2*radius+1, stride=1, padding=radius)
    return (field == best).flatten(2).transpose(1, 2)


def smooth_peaks(rows, lengths):
    """Refine candidates with symmetric, constant-velocity same-color support.

    Keep anchors at discontinuities, phase boundaries and ambiguous crossings.
    Never fill a gap or change color or confidence. Output is an estimate.
    """
    if not lengths or min(lengths) < 1 or sum(lengths) != len(rows):
        raise ValueError("invalid phase lengths")
    output = []
    start = 0
    for length in lengths:
        stop = start + length
        for t in range(start, stop):
            frame = []
            for x, y, color, score in rows[t]:
                sx, sy, weight = x, y, 1.
                for lag in (1, 2, 3):
                    if t-lag < start or t+lag >= stop:
                        break
                    options = []
                    radius = .22 + .48 * lag
                    for a, b, c, _ in rows[t-lag]:
                        if c != color or (a-x)**2 + (b-y)**2 > radius**2:
                            continue
                        for d, e, f, _ in rows[t+lag]:
                            if f != color or (d-x)**2 + (e-y)**2 > radius**2:
                                continue
                            u, v = (a+d)/2, (b+e)/2
                            error = (u-x)**2 + (v-y)**2
                            if error <= .32**2:
                                options.append((error, u, v))
                    options.sort()
                    if not options or (len(options) > 1 and options[1][0] - options[0][0] < .04):
                        break
                    error, u, v = options[0]
                    w = 2 / (lag * (1 + error/.04))
                    sx, sy, weight = sx + w*u, sy + w*v, weight + w
                frame.append([sx/weight, sy/weight, color, score])
            output.append(frame)
        start = stop
    return output


def consensus_peaks(rows, lengths):
    """Correct isolated jumps only when two independent tracks predict the same point.

    At 10 Hz, extrapolate from the two nearest measurements on each side.
    Reject ambiguous associations, phase edges and close encounters. This
    estimates positions for existing proposals only, not team assignments.
    """
    if not lengths or min(lengths) < 1 or sum(lengths) != len(rows):
        raise ValueError("invalid phase lengths")

    def prediction(t, direction, x, y, color):
        options = []
        for a, b, c, _ in rows[t + direction]:
            if c != color or (x-a)**2 + (y-b)**2 > 1.2**2:
                continue
            for d, e, f, _ in rows[t + 2*direction]:
                if f != color or (d-a)**2 + (e-b)**2 > .65**2:
                    continue
                u, v = 2*a-d, 2*b-e
                if (u-x)**2 + (v-y)**2 <= .75**2:
                    options.append((u, v, a-d, b-e))
        return options[0] if len(options) == 1 else None

    output = [[list(row) for row in frame] for frame in rows]
    start = 0
    for length in lengths:
        for t in range(start+2, start+length-2):
            for index, (x, y, color, _) in enumerate(rows[t]):
                left = prediction(t, -1, x, y, color)
                right = prediction(t, 1, x, y, color)
                if left is None or right is None:
                    continue
                a, b, dx, dy = left
                c, d, ex, ey = right
                if (a-c)**2 + (b-d)**2 > .25**2 or (dx+ex)**2 + (dy+ey)**2 > .22**2:
                    continue
                u, v = (a+c)/2, (b+d)/2
                if (x-u)**2 + (y-v)**2 < .15**2:
                    continue
                if any(j != index and (u-p)**2 + (v-q)**2 < 1.1**2
                       for j, (p, q, *_rest) in enumerate(rows[t])):
                    continue
                output[t][index][:2] = [(x+2*u)/3, (y+2*v)/3]
        start += length
    return output


def motion_support(scores, lengths, ny):
    """Short, bidirectional evidence paths on the 10 Hz, 12.5 cm field grid.

    Neighboring frames can change rank, never create a supported cell. Stop
    at phase boundaries and use a finite penalty for missing neighboring views.
    """
    if (scores.ndim != 3 or scores.shape[2] != 2 or sum(lengths) != len(scores)
            or not lengths or min(lengths) < 1 or ny < 1 or scores.shape[1] % ny):
        raise ValueError("invalid field sequence")
    result = []
    for phase in scores.split(lengths):
        field = phase.transpose(1, 2).reshape(len(phase), 2, -1, ny)
        total = field.clone()
        for direction in (-1, 1):
            paths = field
            for _ in range(2):
                # 0.5 m per 100 ms along either axis, max-plus continuation.
                best = F.max_pool2d(paths, 9, stride=1, padding=4).clamp_min(-12)
                neighbor = best.roll(direction, dims=0)
                neighbor[0 if direction == 1 else -1] = 0
                paths = field + .5 * neighbor
            total = total + .5 * neighbor
        result.append(total.flatten(2).transpose(1, 2))
    return torch.cat(result)


# Fixed 720p/1080p development pairs from the Bourne RTX 5080 replay.
# Do not infer a new alignment from a similar name, duration or frame rate.
PAIRS = {
    HOPPER: ("a934ca7e4ff1e9e2b5fc6e9c9daaa87c5d59293cec5daef39e57fd8e0c9dc66d",
             "77040155:ef01ea3d6a22b4c5", "122063417:6ad44f6a2ce24d77", 12871, 60.),
    SAN_DIEGO: ("62533be41dd3c1d288167532ba8b775ca6b54a868f0f45bcde25df01e0524ab2",
                "60122173:a8b5b901d3e0d6ca", "114783218:fc3635454ddc6c89", 12856, 60000/1001),
}


def evaluation_inputs(root, config, result):
    key = config["key"]
    if result["sha256"] != config["sha256"]:
        raise ValueError("registration video mismatch")
    if key == CURIE:
        return json.loads((root / f"matches/{key}.json").read_bytes()), root / "local/cur/truth"
    sha, fingerprint, truth, count, fps = PAIRS[key]
    request = json.loads((root / f"paired/{key}/request.json").read_bytes())
    labels = root / f"parallax/data/eval/ground_truth/{key}"
    if (sha != config["sha256"] or sha != request["sha256"] or config["video"] != fingerprint
            or result["frame_count"] != count or result["fps"] != fps or config["fps"] != fps
            or len(list(labels.glob("*.json"))) != 6):
        raise ValueError("unexpected development fixture")
    video = dict(fingerprint=truth, frame_count=count, fps=fps)
    return dict(request["match"], video=video, aligned_encodes=[dict(fingerprint=fingerprint)]), labels


def check_split(checkpoint, key):
    manifest = json.loads(checkpoint.with_name("manifest.json").read_bytes())
    used = manifest["training"] + manifest["validation"]
    if (not used or f"{key}.npz" in used or any(manifest["sources"][n]["key"] == key
                                                for n in used)):
        raise ValueError("cannot evaluate a training or checkpoint selection match")


def project_batch(models, images, pixels, mirror=False, phases=False, center_pixels=None,
                  *, mixture=False, background=None):
    """Average log scores in field space. Pixels are in the first model's grid.
    Flipping an output grid directly
    would shift centers by stride-1 input pixels for a stride-aligned width.
    """
    totals = {}
    for model in models:
        views = center_pixels if getattr(model, "center", False) else pixels
        dual = getattr(model, "dual", False)
        if dual or getattr(model, "center", False):
            # A singleton field cell would otherwise broadcast its evidence
            # across every bottom projection during fusion.
            if (center_pixels is None or center_pixels.keys() != pixels.keys()
                    or any(center_pixels[k].shape != uv.shape for k, uv in pixels.items())):
                raise ValueError("missing aligned box center grids")
        for flipped in ((False, True) if mirror else (False,)):
            view = images.flip(-1) if flipped else images
            step = model.stride // 2
            offsets = ((0, 0), (step, 0), (0, step), (step, step)) if phases else ((0, 0),)
            for dx, dy in offsets:
                shifted = view
                if dx or dy:
                    shifted = F.pad(view, (dx, -dx, dy, -dy), mode="replicate")
                kwargs = {"anchors": True} if dual else {}
                if getattr(model, "foreground", None) is not None:
                    if background is None:
                        raise ValueError("foreground checkpoint requires background")
                    plate = background.flip(-1) if flipped else background
                    if dx or dy:
                        plate = F.pad(plate, (dx, -dx, dy, -dy), mode="replicate")
                    kwargs["background"] = plate
                logits = model(shifted, **kwargs)
                spatial = logits.flatten(2).log_softmax(-1).reshape_as(logits)
                def project(maps, uv):
                    if models[0].stride != model.stride:
                        uv = uv * (models[0].stride / model.stride)
                    if flipped:
                        uv = uv.clone()
                        uv[..., 0] = (images.shape[-1] - 1) / model.stride - uv[..., 0]
                    if dx or dy:
                        uv = uv + uv.new_tensor([dx, dy]) / model.stride
                    return sample(maps, uv)

                for name, uv in views.items():
                    scores = project(spatial[:, :2], uv)
                    if dual:
                        # One vote per encoder, requiring support at both anchor positions.
                        scores = (scores + project(spatial[:, 2:], center_pixels[name])) * .5
                    if name not in totals:
                        totals[name] = scores
                    elif mixture:
                        # Change only the ensemble reduction, not field support.
                        prev = totals[name]
                        missing = prev.isneginf() | scores.isneginf()
                        totals[name] = torch.logaddexp(prev, scores).masked_fill(missing, -torch.inf)
                    else:
                        totals[name] = totals[name] + scores
    count = len(models) * (2 if mirror else 1) * (4 if phases else 1)
    return {k: v - log(count) if mixture else v / count for k, v in totals.items()}


def checkpoint_digests(paths):
    digests = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    if len(set(digests)) != len(paths):
        raise ValueError("duplicate checkpoint")
    return digests


@torch.no_grad()
def compare(root, checkpoint, output, device="cuda", decoders=False, key=CURIE,
            ensemble=(), mirror=False, raw_crop=False, boxes=False, phases=False, trajectory=False,
            spaced_only=False, mixture=False, plate_samples=None, posts=False):
    from .video_front import _layout

    if output.exists():
        raise FileExistsError(output)
    if spaced_only and not (raw_crop and trajectory):
        raise ValueError("spaced-only requires --raw-crop and --trajectory")
    if trajectory and not (boxes and decoders):
        raise ValueError("trajectory requires --boxes and --decoders")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if key not in (CURIE, HOPPER, SAN_DIEGO):
        raise ValueError("not a development match")
    paths = [checkpoint, *ensemble]
    digests = checkpoint_digests(paths)
    if key != CURIE or ensemble or spaced_only:
        for path in paths:
            check_split(path, key)
    models = [BumperPyramid.restore(path, device) for path in paths]
    has_foreground = any(m.foreground is not None for m in models)
    if plate_samples is not None and (not has_foreground or not 0 <= plate_samples <= 31):
        raise ValueError("plate samples require a foreground checkpoint and a count from 0 to 31")
    if has_foreground and plate_samples is None:
        plate_samples = 31
    model = models[0]
    use_centers = any(m.center or m.dual for m in models)
    if use_centers and not boxes:
        raise ValueError("box center checkpoints require --boxes")
    paired = root / "paired" / key
    para, crab = (root / "auto5", root / "test1") if key == CURIE else (paired / "para", paired / "crab")
    size, views = _layout(para / "calibrations")
    view, camera = views["main"]
    if size != (1280, 720) or view["crop"] != [0, 0, 1280, 469]:
        raise ValueError("expected full-width main broadcast crop")
    xy = torch.cartesian_prod(torch.arange(.0625, 16.54, .125), torch.arange(.0625, 8.07, .125))
    rgb, matrix, _, config = load(root, xy, key, full=True, antialias=True, scale=2, teachers=False,
                                  raw_crop=raw_crop)
    match, labels = evaluation_inputs(root, config, json.loads((crab / "result.json").read_bytes()))
    raw = (crab / "homography.json").read_bytes()
    frames = sum(config["index"], [])
    rectify = None if raw_crop else camera
    grids = {name: registered_grid(json.loads(raw), frames, xy.numpy(), offset, model.stride, rectify)
             for name, offset in (("radial", 0.), ("radial_center", .35))}
    center_grids = {}
    if use_centers or spaced_only:
        grids.clear()
    if boxes:
        for cm in ((10,) if spaced_only else (0, 4, 8, 10, 12)):
            if any(not m.center for m in models):
                grids[f"box{cm}"] = registered_grid(json.loads(raw), frames, xy.numpy(), 0.,
                                                    model.stride, rectify, clearance=cm/100)
            if use_centers:
                center_grids[f"box{cm}"] = registered_grid(json.loads(raw), frames, xy.numpy(), 0.,
                                                            model.stride, rectify, clearance=cm/100, center=True)
    grid = xy.to(device)
    ny = len(xy[:, 1].unique())
    rows = {} if spaced_only else {name: [] for name in (grids or center_grids)}
    if not raw_crop and not use_centers:
        projected = F.pad(grid, (0, 1), value=1) @ matrix.to(device).T
        base = projected[:, :2] / projected[:, 2:] / model.stride
        rows["pinhole"] = []
    fields, sequence = [], []
    background = None
    if plate_samples:
        background = background_plate(rgb[:, 0], plate_samples).to(device)
        if posts:
            background = obstruct(background)
    for batch in rgb[:, 0].split(24):
        def take(streams):
            return {k: torch.from_numpy(np.stack([next(s) for _ in batch])).to(device)
                    for k, s in streams.items()}
        centers = take(center_grids)
        pixels = take(grids) or centers
        if "pinhole" in rows:
            pixels["pinhole"] = base.expand(len(batch), -1, -1)
        images = batch.to(device)
        if posts:
            images = obstruct(images)
        projected = project_batch(models, images, pixels, mirror, phases, centers,
                                  mixture=mixture, background=images if plate_samples == 0 else background)
        for name, scores in projected.items():
            if spaced_only:
                rows.setdefault("box10_spaced", []).extend(
                    peaks(scores, grid, separation=.875, color_cap=3, refine=True))
                continue
            rows[name].extend(peaks(scores, grid))
            if decoders and name.startswith("box"):
                rows.setdefault(name + "_roster", []).extend(peaks(scores, grid, refine=True, color_cap=3))
                if name == "box10":
                    if trajectory:
                        sequence.append(scores)
                    mass = half_meter_mass(scores, ny)
                    for suffix, values in (("mass", mass), ("spaced", scores)):
                        rows.setdefault(name + "_" + suffix, []).extend(
                            peaks(values, grid, separation=.875, color_cap=3, refine=True))
            if decoders and name == "radial_center":
                fields.append(scores)
    if decoders and fields:
        raw_scores = torch.cat(fields)
        temporal = motion_support(raw_scores, list(map(len, config["index"])), ny)
        maxima = local_maxima(raw_scores, ny)
        for name, values, opts in (
            ("refined", raw_scores, dict(refine=True)),
            ("roster", raw_scores, dict(refine=True, color_cap=3)),
            ("motion", temporal, dict(refine=True)),
            ("motion_roster", temporal, dict(refine=True, color_cap=3)),
            ("maxima", raw_scores.masked_fill(~maxima, -torch.inf), {}),
            ("maxima_roster", raw_scores.masked_fill(~maxima, -torch.inf), dict(color_cap=3)),
            ("maxima_motion", temporal.masked_fill(~maxima, -torch.inf), dict(color_cap=3)),
        ):
            rows[name] = []
            for batch in values.split(24):
                rows[name].extend(peaks(batch, grid, **opts))
    if spaced_only:
        rows["box10_spaced_smooth"] = smooth_peaks(rows["box10_spaced"], list(map(len, config["index"])))
    elif trajectory:
        lengths = list(map(len, config["index"]))
        scores = torch.cat(sequence)
        motion = motion_support(scores, lengths, ny)
        maxima = local_maxima(scores, ny)
        for name, values in (("path", motion), ("peak", scores.masked_fill(~maxima, -torch.inf)),
                             ("path_peak", motion.masked_fill(~maxima, -torch.inf))):
            rows[name] = []
            for batch in values.split(24):
                rows[name].extend(peaks(batch, grid, separation=.75, refine=True, color_cap=3))
        for name in ("box10_roster", "box10_spaced", "box12_roster", "path", "peak", "path_peak"):
            rows[name + "_smooth"] = smooth_peaks(rows[name], lengths)
    if trajectory:
        rows["box10_spaced_consensus"] = consensus_peaks(rows["box10_spaced"], list(map(len, config["index"])))
    counts = {k: score_match(config, v, match, labels)
              for k, v in rows.items()}
    result = dict(counts=counts, config=config, predictions=rows,
                  raw_crop=raw_crop, boxes=boxes, phases=phases, trajectory=trajectory, mixture=mixture,
                  center_anchors=[m.center for m in models],
                  dual_anchors=[m.dual for m in models],
                  foreground=[m.foreground is not None for m in models],
                  plate_samples=plate_samples, posts=posts,
                  registration_sha256=hashlib.sha256(raw).hexdigest(),
                  checkpoint_sha256=digests[0], ensemble_sha256=digests[1:], mirror=mirror)
    with output.open("x") as stream:
        json.dump(result, stream, allow_nan=False)
    print(json.dumps(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--decoders", action="store_true")
    parser.add_argument("--ensemble", type=Path, nargs="+", default=())
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--mixture", action="store_true", help="average projected probabilities instead of logs")
    parser.add_argument("--boxes", action="store_true")
    parser.add_argument("--trajectory", action="store_true", help="compare temporal box decoders")
    parser.add_argument("--spaced-only", action="store_true", help="only evaluate box10_spaced and its smoothing")
    parser.add_argument("--phases", action="store_true", help="average four aligned sub-stride crops")
    parser.add_argument("--raw-crop", action="store_true")
    parser.add_argument("--posts", action="store_true", help="fixed synthetic vertical obstruction challenge")
    parser.add_argument("--plate-samples", type=int,
                        help="foreground reference samples (default 31); 0 zeros the difference input")
    parser.add_argument("--key", choices=(CURIE, HOPPER, SAN_DIEGO), default=CURIE)
    compare(**vars(parser.parse_args()))
