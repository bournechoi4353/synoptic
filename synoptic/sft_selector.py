"""Synthetic partial-cue specialist on two frozen per-view heading maps."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .sft_guard import ConflictGuard, GuardedPose, quarter_control
from .sft_pose import FieldPose, evaluate, measure, scene


class CueSelector(nn.Module):
    """Select an existing strong vector only where averaging diluted a lone cue."""

    def __init__(self, guard, threshold=.5):
        super().__init__()
        if not 0 < threshold < 1:
            raise ValueError("selector threshold must be between zero and one")
        self.cutoff = math.log(threshold/(1-threshold))
        self.guard = guard.requires_grad_(False).eval()
        self.detector = ConflictGuard()

    def train(self, mode=True):
        super().train(mode)
        self.guard.eval()
        return self

    def forward(self, output, vectors, visible):
        if vectors.shape[1] == 1 and not self.training:
            return output
        logits = self.detector.logits(vectors, visible)
        if self.training:
            return logits[..., None]
        guarded = self.guard(output, vectors, visible)
        strength = guarded[..., 1:].norm(dim=-1)
        a, b = vectors.unbind(1)
        u, v = a.norm(dim=-1), b.norm(dim=-1)
        # Never revive a veto (zero), overwrite a known heading or resolve
        # two supported headings. The center channel is untouched.
        recover = ((logits > self.cutoff) & (strength > 0) & (strength < .5)
                   & (torch.maximum(u, v) >= .65) & (torch.minimum(u, v) < .3))
        best = torch.where((u > v)[..., None], a, b)
        heading = torch.where(recover[..., None], best, guarded[..., 1:])
        return torch.cat((guarded[..., :1], heading), -1)


@torch.no_grad()
def probe(model, seed, device, batches):
    results = {}
    marked = torch.ones(16, 6, dtype=torch.bool, device=device)
    for camera in range(2):
        views = torch.zeros(16, 2, 6, dtype=torch.bool, device=device)
        views[:, camera] = True
        errors = []
        for i in range(batches):
            torch.manual_seed(seed + i)
            rgb, matrices, grid, centers, yaw = scene(16, device, True, marked=marked, cue_views=views)
            output = model(rgb, matrices, marked[:, :2], grid)
            _, angles = measure(output, grid, centers, yaw, 1, directed=True)
            errors.append(angles)
        angles = torch.cat(errors)
        results[f"cue_{camera+1}"] = dict(total=batches*96, hits=len(angles),
                                         known=int(angles.isfinite().sum()),
                                         within10=int((angles <= 10).sum()),
                                         beyond45=int((angles > 45).sum()))
    return dict(partial=results, quarter=quarter_control(model, seed, device, batches),
                controls=evaluate(model, 1, seed, device, batches, directed=True))


def _pose(checkpoint, saved):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if not state.get("directed") or not state.get("late") or saved.get("pose_sha256") != digest:
        raise ValueError("expected matching directed late pose and guard")
    model = GuardedPose(FieldPose(wide=state["wide"], late=True,
                                 color_invariant=state.get("color_invariant", False)))
    model.pose.load_state_dict(state["model"])
    return model, digest


def restore(checkpoint, selector, device="cpu"):
    """Reload a frozen pose and its combined guard/selector for inference."""
    saved = torch.load(selector, map_location="cpu", weights_only=True)
    model, _ = _pose(checkpoint, saved)
    model.guard = CueSelector(model.guard, saved.get("threshold", .5))
    model.guard.load_state_dict(saved["selector"])
    return model.requires_grad_(False).to(device).eval()


def train(checkpoint, guard, output, steps=400, seed=42, evaluation_seed=21031,
          device="cuda", batches=8, conservative=False, threshold=.5):
    if min(steps, batches) < 1:
        raise ValueError("positive training and evaluation budgets required")
    if output.exists():
        raise FileExistsError(output)
    saved = torch.load(guard, map_location="cpu", weights_only=True)
    torch.manual_seed(seed)
    model, digest = _pose(checkpoint, saved)
    model.guard.load_state_dict(saved["guard"])
    selector = CueSelector(model.guard, threshold)
    model.guard = selector
    model.to(device).train()
    optimizer = torch.optim.AdamW(selector.detector.parameters(), lr=.004)
    marked = torch.ones(16, 6, device=device, dtype=torch.bool)
    for step in range(steps):
        views = torch.rand(16, 2, 6, device=device) < .6
        turns = torch.randint(3, marked.shape, device=device)
        rgb, matrices, grid, centers, _ = scene(16, device, step % 4 != 0, marked=marked,
                                               cue_views=views, turns=turns)
        if conservative and step % 2:
            # Missing evidence from an occluded marker can resemble a blank
            # side. Do not teach that a hidden contradiction is agreement.
            camera = (step // 2) % 2
            start = (step * 13) % 105
            rgb[:, camera, :, :, start:start+24] = 70
            matrices[:, camera, :2, 2] += torch.rand(16, 2, device=device)*4 - 2
        logits = model(rgb, matrices, marked[:, :2], grid).squeeze(-1)
        distance, index = (grid[:, :, None] - centers[:, None, None]).norm(dim=-1).min(-1)
        target = (views.sum(1) == 1).gather(1, index.flatten(1)).reshape_as(index)
        keep = (distance <= .25) & logits.isfinite()
        weights = torch.where(target[keep], .1, 1.) if conservative else None
        loss = F.binary_cross_entropy_with_logits(logits[keep], target[keep].float(), weight=weights)
        if not loss.isfinite():
            raise RuntimeError("no finite selector training loss")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    selected = probe(model, evaluation_seed, device, batches)
    model.guard = selector.guard
    baseline = probe(model, evaluation_seed, device, batches)
    report = dict(seed=seed, steps=steps, batches=batches, evaluation_seed=evaluation_seed,
                  conservative=conservative, threshold=threshold,
                  pose_sha256=digest, guard_sha256=hashlib.sha256(guard.read_bytes()).hexdigest(),
                  baseline=baseline, selected=selected)
    with output.open("xb") as stream:
        torch.save(dict(selector=selector.state_dict(), **report), stream)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "guard", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--evaluation-seed", type=int, default=21031)
    parser.add_argument("--conservative", action="store_true")
    parser.add_argument("--threshold", type=float, default=.5)
    print(json.dumps(train(**vars(parser.parse_args())), allow_nan=False))
