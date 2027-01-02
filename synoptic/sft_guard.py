"""Train a local two-camera disagreement detector on frozen synthetic pose maps."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .sft_pose import FieldPose, evaluate, measure, scene


class ConflictGuard(nn.Module):
    """View-order and heading invariant; may withhold, never create, a heading."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 12, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(12, 12, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(12, 1, 1))

    def logits(self, vectors, visible):
        if vectors.shape[1] != 2:
            raise ValueError("conflict guard requires two camera slots")
        paired = (visible.squeeze(-1) & vectors.isfinite().all(-1)).all(1)
        x, y = vectors.masked_fill(~paired[:, None, ..., None], 0).unbind(1)
        u, v = x.norm(dim=-1), y.norm(dim=-1)
        features = torch.stack((torch.minimum(u, v), torch.maximum(u, v), (x*y).sum(-1)), 1)
        return self.net(features).squeeze(1).masked_fill(~paired, -torch.inf)

    def forward(self, output, vectors, visible):
        if vectors.shape[1] == 1 and not self.training:
            return output
        logits = self.logits(vectors, visible)
        if self.training:
            return logits[..., None]
        return torch.cat((output[..., :1], output[..., 1:].masked_fill((logits >= 0)[..., None], 0)), -1)


class GuardedPose(nn.Module):
    def __init__(self, pose):
        super().__init__()
        self.pose = pose.requires_grad_(False).eval()
        self.guard = ConflictGuard()

    def train(self, mode=True):
        super().train(mode)
        self.pose.eval()
        return self

    def forward(self, rgb, matrices, valid, grid):
        return self.pose(rgb, matrices, valid, grid, veto=True, guard=self.guard)


@torch.no_grad()
def quarter_control(model, seed, device, batches=8, *, veto=False):
    """Adjacent (not opposite) markers should not produce a halfway heading."""
    torch.manual_seed(seed)
    model.eval()
    accepted = []
    marked = torch.ones(16, 6, dtype=torch.bool, device=device)
    for _ in range(batches):
        rgb, matrices, grid, centers, yaw = scene(16, device, True, marked=marked,
                                                  turns=marked.long())
        kwargs = {"veto": True} if veto else {}
        output = model(rgb, matrices, marked[:, :2], grid, **kwargs)
        measure(output, grid, centers, yaw, 1, directed=True, accepted=accepted)
    return int(sum(accepted))


def train(checkpoint, output, steps=500, seed=42, device="cuda", batches=8, *,
          conservative=False, evaluation_seed=19027):
    if steps < 1 or batches < 1:
        raise ValueError("positive training and evaluation budgets required")
    if output.exists():
        raise FileExistsError(output)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not state.get("late") or not state.get("directed"):
        raise ValueError("requires directed late fusion checkpoint")
    torch.manual_seed(seed)
    pose = FieldPose(wide=state["wide"], late=True, color_invariant=state.get("color_invariant", False))
    pose.load_state_dict(state["model"])
    model = GuardedPose(pose).to(device)
    optimizer = torch.optim.AdamW(model.guard.parameters(), lr=.004)
    marked = torch.ones(16, 6, device=device, dtype=torch.bool)
    for step in range(steps):
        turns = torch.randint(4, marked.shape, device=device).clamp_min(1) - 1
        rgb, matrices, grid, centers, _ = scene(16, device, step % 4 != 0, marked=marked, turns=turns)
        if conservative and step % 2:
            # Favor retaining consistent cues under partial occlusion and
            # registration drift, even if the other view is ambiguous.
            start = 16 + (step * 7) % 75
            camera = (step // 2) % 2
            rgb[:, camera, :, :, start:start+24] = 70
            matrices[:, 1-camera, :2, 2] += torch.rand(16, 2, device=device)*5 - 2.5
        elif not conservative and step % 4 == 1:
            rgb[:, 0, :, :, 48:72] = 70
            matrices[:, 1, 1, 2] += 2
        logits = model(rgb, matrices, marked[:, :2], grid).squeeze(-1)
        distances = (grid[:, :, None] - centers[:, None, None]).norm(dim=-1)
        distance, nearest = distances.min(-1)
        target = turns.gather(1, nearest.flatten(1)).reshape_as(nearest) != 0
        keep = (distance <= .25) & logits.isfinite()
        losses = F.binary_cross_entropy_with_logits(logits[keep], target[keep].float(), reduction="none")
        if conservative:
            losses = losses * torch.where(target[keep], .1, 1.)
        loss = losses.mean()
        if not loss.isfinite():
            raise RuntimeError("no finite conflict training loss")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    report = dict(seed=seed, steps=steps, batches=batches, conservative=conservative,
                  evaluation_seed=evaluation_seed,
                  pose_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  synthetic=evaluate(model, state["weight"], evaluation_seed, device, batches, directed=True),
                  baseline=evaluate(pose, state["weight"], evaluation_seed, device, batches,
                                    directed=True, veto=True),
                  quarter_raw=quarter_control(pose, evaluation_seed, device, batches),
                  quarter_veto=quarter_control(pose, evaluation_seed, device, batches, veto=True),
                  quarter_guard=quarter_control(model, evaluation_seed, device, batches))
    with output.open("xb") as stream:
        torch.save(dict(guard=model.guard.state_dict(), **report), stream)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--evaluation-seed", type=int, default=19027)
    parser.add_argument("--conservative", action="store_true")
    print(json.dumps(train(**vars(parser.parse_args())), allow_nan=False))
