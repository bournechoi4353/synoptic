"""Single-pass calibrated footprint detector and synthetic symmetry probe.

Field x increases with column and y with row. Angles increase from +x to +y.
Default: square bumper axes. Directed mode requires a synthetic front cue.
"""

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .sft_backbone import Residual, WideKernel, block
from .sft_geometry import project_views


def lattice(height, width, pitch, device):
    y, x = torch.meshgrid(torch.arange(height, device=device),
                          torch.arange(width, device=device), indexing="ij")
    return torch.stack((x, y), -1).float() * pitch


def footprint(angle):
    return torch.stack(((4 * angle).cos(), (4 * angle).sin()), -1)


def axes(vectors, threshold=.5, *, directed=False):
    """Return radians modulo pi/2 (2*pi for marked fronts), or NaN if ambiguous."""
    if not 0 < threshold <= 1:
        raise ValueError("invalid resultant threshold")
    valid = torch.isfinite(vectors).all(-1) & (vectors.norm(dim=-1) >= threshold)
    order = 1 if directed else 4
    angle = torch.atan2(vectors[..., 1], vectors[..., 0]) / order
    return (angle % (math.tau / order)).masked_fill(~valid, torch.nan)


def angle_error(predicted, reference, *, directed=False):
    half = math.pi if directed else math.pi/4
    return ((predicted - reference + half) % (2*half) - half).abs()


def veto_conflicts(output, vectors, visible):
    """Abstain on opposing supported headings, without changing the center map."""
    confident = visible & (vectors.norm(dim=-1, keepdim=True) >= .5)
    opposed = ((vectors * output[:, None, ..., 1:]).sum(-1, keepdim=True) < 0)
    reject = (confident & opposed).any(1)
    return torch.cat((output[..., :1], output[..., 1:].masked_fill(reject, 0)), -1)


class FieldPose(nn.Module):
    """One shared encoder, masked camera fusion, then joint center and yaw maps."""

    def __init__(self, wide=False, isolated=False, late=False, *, color_invariant=False):
        super().__init__()
        self.color_invariant = color_invariant
        mixer = WideKernel if wide else Residual
        self.encoder = nn.Sequential(block(3, 16), block(16, 24, 2), Residual(24))
        self.bev = nn.Sequential(block(25, 32), mixer(32), mixer(32), mixer(32),
                                 nn.Conv2d(32, 3, 1))
        # Keep the detector initialization identical to the location-only
        # control. Stop yaw gradients before they reach the shared encoder.
        self.angle_branch = (nn.Sequential(block(25, 32), mixer(32), mixer(32), mixer(32),
                                           nn.Conv2d(32, 2, 1)) if isolated else None)
        if late and isolated:
            raise ValueError("late fusion requires joint gradients")
        self.gate = nn.Conv2d(32, 1, 1) if late else None
        if late:
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def forward(self, rgb, matrices, valid, grid, *, veto=False, guard=None):
        """RGB bytes [B,V,3,H,W], field-to-image homographies [B,V,3,3]."""
        if veto and (self.training or self.gate is None):
            raise ValueError("veto requires late fusion in evaluation mode")
        if guard is not None and (self.training or self.gate is None):
            raise ValueError("guard requires late fusion in evaluation mode")
        if rgb.ndim != 5 or rgb.dtype != torch.uint8 or rgb.shape[2] != 3:
            raise ValueError("expected RGB byte images")
        b, v = rgb.shape[:2]
        if matrices.shape != (b, v, 3, 3) or valid.shape != (b, v) or valid.dtype != torch.bool:
            raise ValueError("invalid camera registration")
        if grid.ndim != 3 or grid.shape[-1] != 2:
            raise ValueError("expected a 2D field lattice")
        # Do not let missing cameras participate in encoder batch statistics.
        matrices = matrices.float()
        valid = valid & matrices.isfinite().all((-1, -2)) & (torch.linalg.det(matrices) != 0)
        if valid.any():
            pixels = rgb[valid].float() / 255
            if self.color_invariant:
                # Preserve brightness and chroma contrast but discard channel names.
                pixels = pixels.sort(dim=1).values
            features = self.encoder(pixels)
            maps = features.new_zeros((b, v, *features.shape[1:]))
            maps[valid] = features
        else:
            return matrices.new_full((b, *grid.shape[:2], 3), torch.nan)
        transform = matrices * matrices.new_tensor([.5, .5, 1.])[:, None]
        if self.gate is not None:
            # Treat cameras as separate time slots so projection does not
            # average away edges before the field-space convolutions.
            tokens, support = project_views(maps[:, :, None], transform[:, :, None],
                                            valid[:, :, None], grid.flatten(0, 1))
            inputs = torch.cat((tokens, support[..., None].to(tokens)), -1)
            inputs = inputs.reshape(b, v, *grid.shape[:2], -1)
            visible = support.reshape(b, v, *grid.shape[:2], 1)
            active = support.any(-1)
            if not active.any():
                return matrices.new_full((b, *grid.shape[:2], 3), torch.nan)
            hidden = self.bev[:-1](inputs[active].movedim(-1, 1))
            predictions = torch.cat((self.bev[-1](hidden), self.gate(hidden)), 1)
            views = predictions.new_zeros((b, v, *grid.shape[:2], 4))
            views[active] = predictions.movedim(1, -1)
            # Finite sentinel avoids undefined softmax gradients off field.
            logits = views[..., 3:].masked_fill(~visible, torch.finfo(views.dtype).min)
            output = (views[..., :3] * logits.softmax(1)).sum(1)
            if veto:
                output = veto_conflicts(output, views[..., 1:3], visible)
            if guard is not None:
                output = guard(output, views[..., 1:3], visible)
            return output.masked_fill(~visible.any(1), torch.nan)
        tokens, support = project_views(maps[:, None], transform[:, None], valid[:, None],
                                        grid.flatten(0, 1))
        inputs = torch.cat((tokens, support[..., None].to(tokens)), -1)
        inputs = inputs.reshape(b, *grid.shape[:2], -1).movedim(-1, 1)
        output = self.bev(inputs)
        if self.angle_branch is not None:
            output = torch.cat((output[:, :1], self.angle_branch(inputs.detach())), 1)
        output = output.movedim(1, -1)
        return output.masked_fill(~support.reshape(b, *grid.shape[:2], 1), torch.nan)


def scene(batch, device, stress=False, *, marked=None, cue="cyan", turns=None, cue_views=None):
    """Six separated square rings, two affine cameras. No real images or labels."""
    if not 0 <= stress <= 1:
        raise ValueError("stress must be between zero and one")
    if cue_views is not None and (marked is None or cue_views.shape != (batch, 2, 6)
                                  or cue_views.dtype != torch.bool):
        raise ValueError("expected boolean cue visibility per camera and robot")
    if cue not in ("cyan", "yellow", "magenta", "conflict") or (marked is None and cue != "cyan"):
        raise ValueError("invalid directed cue")
    if turns is not None and (marked is None or cue == "conflict" or turns.shape != marked.shape
                              or not ((turns == 0) | (turns == 1) | (turns == 2)).all()):
        raise ValueError("expected 0, 1 or 2 quarter turns per marked robot")
    def rand(*shape):
        return torch.rand(*shape, device=device)

    # Random sequential packing; skip candidates too close to a previous center.
    candidates = rand(batch, 96, 2) * torch.tensor([6.6, 2.6], device=device) + .7
    centers = [candidates[:, 0]]
    for _ in range(5):
        far = (candidates - centers[-1][:, None]).square().sum(-1) > 1.04**2
        allowed = far if len(centers) == 1 else allowed & far
        index = allowed.float().argmax(1)
        centers.append(candidates[torch.arange(batch, device=device), index])
    if not allowed.any(1).all():
        raise RuntimeError("synthetic packing failed")
    centers = torch.stack(centers, 1)
    yaw = rand(batch, 6) * math.pi/2
    if marked is not None:
        if marked.shape != yaw.shape or marked.dtype != torch.bool:
            raise ValueError("expected one boolean front cue per robot")
        yaw = yaw * 4
    size = .37 + rand(batch, 6) * .1
    grid = lattice(32, 64, .125, device)
    # Small camera shear and foreshortening; second camera sees the opposite side.
    matrices = torch.eye(3, device=device).repeat(batch, 2, 1, 1)
    matrices[:, :, 0, 0] = 14
    matrices[:, :, 1, 1] = 8 + 5 * rand(batch, 2) - 3 * stress
    matrices[:, :, 0, 1] = (rand(batch, 2) - .5) * (4 + 3 * stress)
    matrices[:, 1, :2, :2] *= -1
    matrices[:, :, :2, 2] = torch.tensor([64., 32.], device=device) - (
        matrices[:, :, :2, :2] @ torch.tensor([4., 2.], device=device))
    pixels = F.pad(lattice(64, 128, 1., device).flatten(0, 1), (0, 1), value=1)
    field = (pixels @ torch.linalg.inv(matrices).transpose(-1, -2))[..., :2]
    dx, dy = (field[:, :, :, None] - centers[:, None, None]).unbind(-1)
    c, s = yaw.cos()[:, None, None], yaw.sin()[:, None, None]
    radius = torch.maximum((dx*c + dy*s).abs(), (dy*c - dx*s).abs())
    rings = (1 - (radius - size[:, None, None]).abs() * 10).clamp_min(0)
    colors = rand(batch, 6, 3) * .45 + .5
    signal = rings @ colors[:, None]
    if marked is not None:
        # Test cue transfer without changing geometry, exposure or noise.
        along, across = dx*c + dy*s, dy*c - dx*s
        if turns is not None:
            # Only camera two sees the contradictory cue; the body stays fixed.
            turn = turns[:, None]
            a, b = along[:, 1], across[:, 1]
            second = torch.where(turn == 1, b, torch.where(turn == 2, -a, a))
            along = torch.stack((along[:, 0], second), 1)
            across = torch.stack((across[:, 0], torch.where(turn == 1, -a, b)), 1)
        if cue == "conflict":
            # Two equally supported but opposite cues, one per camera.
            along = along * along.new_tensor([1., -1.])[None, :, None, None]
        front = (along > across.abs()) & marked[:, None, None]
        if cue_views is not None:
            front = front & cue_views[:, :, None]
        tint = colors.new_tensor([float(cue in ("magenta", "yellow")),
                                  float(cue != "magenta"), float(cue != "yellow")])
        signal += (rings * front) @ (tint - colors)[:, None]
    noise = (.14 + .18 * stress) * rand(*signal.shape)
    images = (signal + noise).reshape(batch*2, 64, 128, 3).movedim(-1, 1)
    if stress:
        blurred = F.avg_pool2d(images, 3, 1, 1)
        images = blurred if stress == 1 else torch.lerp(images, blurred, stress)
    images = (images.clamp(0, 1) * 255).byte().unflatten(0, (batch, 2))
    return images, matrices, grid, centers, yaw


def objective(output, grid, centers, yaw, weight, *, marked=None):
    distance, nearest = (grid[None, :, :, None] - centers[:, None, None]).square().sum(-1).min(-1)
    if marked is None:
        vectors = footprint(yaw)
    else:
        # No visible cue: train a zero resultant, not an arbitrary direction.
        vectors = torch.stack((yaw.cos(), yaw.sin()), -1) * marked[..., None]
    target = vectors[torch.arange(len(yaw), device=yaw.device)[:, None, None], nearest]
    valid = output.isfinite().all(-1)
    if not valid.any():
        raise ValueError("no camera support for training")
    logits = output.nan_to_num()
    heat = torch.exp(-distance / (2 * .13**2))
    detection = F.binary_cross_entropy_with_logits(logits[..., 0], heat, reduction="none")
    orientation = (logits[..., 1:] - target).square().sum(-1)
    # A valid corner camera may see only empty field. It provides negative
    # detection evidence, not orientation evidence (including when weight=0).
    mass = heat[valid].sum().clamp_min(torch.finfo(heat.dtype).eps)
    return detection[valid].mean() + weight * (heat * orientation)[valid].sum() / mass


def measure(output, grid, centers, yaw, weight, *, directed=False, accepted=None):
    """Six-proposal upper budget; one-to-one nearest unused reference within 0.5 m."""
    scores = output[..., 0].flatten(1)
    scores = scores.masked_fill(~scores.isfinite(), -torch.inf)
    flat = grid.flatten(0, 1)
    unused = torch.ones_like(yaw, dtype=torch.bool)
    errors = []
    for _ in range(6):
        value, index = scores.max(1)
        position = flat[index]
        distances = (centers - position[:, None]).norm(dim=-1)
        distance, ref = distances.masked_fill(~unused, torch.inf).min(1)
        matched = (distance <= .5) & value.isfinite()
        row = torch.arange(len(index), device=index.device)
        unused[row[matched], ref[matched]] = False
        if weight:
            prediction = axes(output.flatten(1, 2)[row, index, 1:], directed=directed)
            if accepted is not None:
                accepted.append((prediction.isfinite() & value.isfinite()).sum())
            errors.append(angle_error(prediction, yaw[row, ref], directed=directed)[matched].rad2deg())
        scores = scores.masked_fill((flat - position[:, None]).norm(dim=-1) < .72, -torch.inf)
    return int((~unused).sum()), torch.cat(errors) if errors else yaw.new_empty(0)


@torch.no_grad()
def evaluate(model, weight, seed, device, batches=8, *, directed=False, veto=False):
    model.eval()
    results = {}
    conditions = ("clean", "stress", "obstructed")
    for condition in conditions + (("unmarked", "yellow", "conflict") if directed else ()):
        torch.manual_seed(seed)
        marked = (torch.full((16, 6), condition != "unmarked", device=device, dtype=torch.bool)
                  if directed else None)
        cue = condition if condition in ("yellow", "conflict") else "cyan"
        samples = [scene(16, device, condition != "clean", marked=marked, cue=cue)
                   for _ in range(batches)]
        if condition == "obstructed":
            # Same stressed scenes. Obscure the main camera; introduce a
            # two-pixel calibration bias in the second camera only.
            for rgb, matrices, *_ in samples:
                rgb[:, 0, :, :, 48:72] = 70
                matrices[:, 1, 1, 2] += 2
        for views in ((2,) if condition == "conflict" else (1, 2)):
            hits, errors, accepted = 0, [], []
            for rgb, matrices, grid, centers, yaw in samples:
                valid = torch.arange(2, device=device).expand(len(rgb), 2) < views
                output = model(rgb, matrices, valid, grid, veto=True) if veto else model(rgb, matrices, valid, grid)
                matched, angles = measure(output, grid, centers, yaw, weight,
                                          directed=directed, accepted=accepted if directed else None)
                hits += matched
                errors.append(angles)
            if condition in ("unmarked", "conflict"):
                results[f"{condition}_{views}"] = dict(total=batches*16*6, hits=hits,
                                                        false_headings=int(sum(accepted)))
                continue
            angles = torch.cat(errors)
            known = angles[angles.isfinite()]
            results[f"{condition}_{views}"] = dict(
                total=batches*16*6, hits=hits, known=len(known), within10=int((known <= 10).sum()),
                median=float(known.median()) if len(known) else None,
                p90=float(known.quantile(.9)) if len(known) else None)
    return results


def run(output, steps=2000, weight=.25, seed=42, wide=False, device="cuda", varied=False,
        isolated=False, late=False, directed=False, vary_cue=False, color_invariant=False):
    if steps < 1 or not math.isfinite(weight) or weight < 0:
        raise ValueError("invalid steps or orientation weight")
    if isolated and not weight:
        raise ValueError("isolated angle branch requires positive weight")
    if directed and not weight:
        raise ValueError("directed heading requires positive weight")
    if vary_cue and not directed:
        raise ValueError("cue variation requires directed heading")
    if late and isolated:
        raise ValueError("late fusion requires joint gradients")
    output.mkdir()
    torch.manual_seed(seed)
    model = FieldPose(wide, isolated, late, color_invariant=color_invariant).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    # Separate scene sequence from initialization so architectures see the same examples.
    torch.manual_seed(seed + 1)
    for step in range(steps):
        # Deterministic schedule leaves centers, yaw and view dropout paired
        # with the unaugmented control. No occluders or registration errors.
        severity = (0., .25, .5, .75, 1.)[step % 5] if varied else 0.
        marked = torch.rand(16, 6, device=device) > .25 if directed else None
        cue = "magenta" if vary_cue and step % 2 else "cyan"
        rgb, matrices, grid, centers, yaw = scene(16, device, severity, marked=marked, cue=cue)
        valid = torch.rand(len(rgb), 2, device=device) > .3
        valid[:, 0] |= ~valid[:, 1]
        loss = objective(model(rgb, matrices, valid, grid), grid, centers, yaw, weight, marked=marked)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % 200 == 0:
            print(step, float(loss.detach()), flush=True)
    result = dict(seed=seed, wide=wide, weight=weight, steps=steps, varied=varied, isolated=isolated,
                  late=late, directed=directed, vary_cue=vary_cue, color_invariant=color_invariant,
                  synthetic=evaluate(model, weight, 19027, device, directed=directed))
    if directed and late:
        result["veto"] = evaluate(model, weight, 19027, device, directed=True, veto=True)
    torch.save(dict(model=model.state_dict(), **result), output / "pose.pt")
    (output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--weight", type=float, default=.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--isolated", action="store_true", help="isolate yaw gradients from detection")
    parser.add_argument("--late", action="store_true", help="learn per-cell weights on per-view pose maps")
    parser.add_argument("--directed", action="store_true", help="probe synthetic front cues and abstention")
    parser.add_argument("--vary-cue", action="store_true", help="alternate cyan and magenta during training")
    parser.add_argument("--color-invariant", action="store_true", help="sort RGB channels per pixel before encoding")
    parser.add_argument("--varied", action="store_true", help="vary shear, compression, blur and noise")
    parser.add_argument("--device", default="cuda")
    run(**vars(parser.parse_args()))
