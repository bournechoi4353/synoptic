"""Compact residual feature pyramid and image-space bottom-center distillation."""

import torch
from torch import nn
from torch.nn import functional as F

from .sft_geometry import project_views


def block(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(cout), nn.SiLU())


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(block(width, width),
                                    nn.Conv2d(width, width, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(width))

    def forward(self, x):
        return F.silu(x + self.layers(x))


class WideKernel(nn.Module):
    """Depthwise spatial mixing followed by a pointwise expansion."""

    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(width, width, 7, padding=3, groups=width, bias=False),
            nn.BatchNorm2d(width), nn.Conv2d(width, 3*width, 1), nn.GELU(),
            nn.Conv2d(3*width, width, 1, bias=False), nn.BatchNorm2d(width))

    def forward(self, x):
        return F.silu(x + self.layers(x))


class Axial(nn.Module):
    """Attend along one field image axis at a time, without fixed-size windows."""

    def __init__(self, width, vertical):
        super().__init__()
        self.vertical = vertical
        self.local = block(width, width)
        self.qkv = nn.Conv2d(width, 3*width, 1)
        self.out = nn.Sequential(nn.Conv2d(width, width, 1, bias=False), nn.BatchNorm2d(width))

    def forward(self, x):
        qkv = self.qkv(self.local(x))
        if self.vertical:
            qkv = qkv.transpose(-2, -1)
        b, c, h, w = qkv.shape
        # One sequence per image row, three heads per sequence.
        qkv = qkv.permute(0, 2, 3, 1).reshape(b*h, w, 3, 3, c//9)
        q, k, v = qkv.transpose(1, 3).unbind(2)
        mixed = F.scaled_dot_product_attention(q, k, v)
        mixed = mixed.transpose(1, 2).reshape(b, h, w, c//3).permute(0, 3, 1, 2)
        if self.vertical:
            mixed = mixed.transpose(-2, -1)
        return F.silu(x + self.out(mixed))


def stage(kind):
    if kind == "axial":
        return Axial(96, False), Axial(96, True)
    if kind == "wide":
        return WideKernel(96), WideKernel(96)
    if kind != "residual":
        raise ValueError("unknown pyramid stage")
    return Residual(96), Residual(96)


class BumperPyramid(nn.Module):
    """Spatially aligned stride-four features; bottom-center logits for blue and red."""

    def __init__(self, stride=4, context=False, detail=False, mixer="residual", center=False,
                 exchange=False):
        super().__init__()
        if stride not in (2, 4):
            raise ValueError("expected output stride two or four")
        self.stride = stride
        self.center = center
        if detail and stride != 2:
            raise ValueError("detail fusion requires stride two")
        self.fine = nn.Sequential(block(3, 24, 2), block(24, 48, 2), Residual(48))
        self.coarse = nn.Sequential(block(48, 96, 2), *stage(mixer),
                                    nn.Conv2d(96, 48, 1))
        self.merge = nn.Sequential(block(96, 48), Residual(48))
        self.head = nn.Conv2d(48, 2 * (4 // stride)**2, 1)
        # Parallel stride-4 and stride-8 streams exchange information twice.
        self.exchange = exchange
        if exchange:
            self.high = nn.Sequential(Residual(48), Residual(48))
            self.down = block(48, 48, 2)
            self.low = nn.Sequential(Residual(48), Residual(48))
        # Optional third pyramid level sees a wider neighborhood at stride 16.
        self.context = (nn.Sequential(block(48, 96, 2), *stage(mixer),
                                      nn.Conv2d(96, 48, 1)) if context else None)
        self.detail = None
        if detail:
            # Learn four aligned phases for the semantic stream, then use
            # the stride-two stem to place the peak on the local image edge.
            self.up = nn.Sequential(nn.Conv2d(48, 96, 1), nn.PixelShuffle(2))
            self.detail = nn.Sequential(block(48, 24), Residual(24))
            self.head = nn.Conv2d(24, 2, 1)

    @classmethod
    def restore(cls, checkpoint, device):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = cls(**state.get("architecture", {}))
        model.load_state_dict(state["model"])
        return model.to(device).eval()

    def features(self, rgb):
        if rgb.ndim != 4 or rgb.dtype != torch.uint8 or rgb.shape[1] != 3:
            raise ValueError("expected [images,3,height,width] RGB bytes")
        stem = self.fine[0](rgb.float() / 255)
        fine = self.fine[2](self.fine[1](stem))
        coarse = self.coarse(fine)
        if self.context is not None:
            coarse = coarse + F.interpolate(self.context(coarse), size=coarse.shape[-2:], mode="nearest")
        if self.exchange:
            high = self.high(fine + F.interpolate(coarse, size=fine.shape[-2:], mode="nearest"))
            coarse = self.low(coarse + self.down(high))
            fine = high
        context = F.interpolate(coarse, size=fine.shape[-2:], mode="nearest")
        merged = self.merge(torch.cat((fine, context), 1))
        if self.detail is None:
            return merged
        up = self.up(merged)[..., :stem.shape[-2], :stem.shape[-1]]
        return self.detail(torch.cat((stem, up), 1))

    def forward(self, rgb):
        logits = self.head(self.features(rgb)).float()
        if self.stride == 2 and self.detail is None:
            # Four learned phases per color at (0,0), (2,0), (0,2), (2,2).
            h, w = rgb.shape[-2:]
            return F.pixel_shuffle(logits, 2)[..., :(h+1)//2, :(w+1)//2]
        return logits

    def field_scores(self, rgb, matrices, xy):
        """Single rectified main camera. No identity, count or visibility inference."""
        if self.center:
            raise ValueError("box center checkpoint requires silhouette projection")
        logits = self(rgb)
        # Compare peaks relative to other locations of the same color.
        spatial = logits.flatten(2).log_softmax(-1).reshape_as(logits)
        transform = logits.new_tensor([1/self.stride, 1/self.stride, 1.])[:, None] * matrices.to(logits)
        valid = torch.ones(len(rgb), 1, 1, device=rgb.device, dtype=torch.bool)
        projected, supported = project_views(spatial[:, None, None], transform[:, None, None],
                                             valid, xy)
        return projected[:, 0].masked_fill(~supported[:, 0, :, None], -torch.inf)


def point_loss(logits, targets, stride=4):
    """Confidence-weighted spatial NLL. No binary absence labels for undetected robots.

    targets: [B,6,4] rows of pixel x,y, class, weight; zero weight is padding.
    Bilinear weights preserve fractional target centers on the output map.
    """
    b, classes, height, width = logits.shape
    if targets.shape != (b, 6, 4) or classes != 2 or stride not in (2, 4):
        raise ValueError("expected six padded targets and two color channels")
    x, y, color, weight = targets.unbind(-1)
    valid = ((x >= 0) & (x < width*stride) & (y >= 0) & (y < height*stride)
             & ((color == 0) | (color == 1)) & (weight > 0))
    if not valid.any():
        return None
    centers = targets[..., :2].clamp_min(0) / stride
    centers = torch.minimum(centers, logits.new_tensor([width-1, height-1]))
    grid = (2 * centers + 1) / logits.new_tensor([width, height]) - 1
    distribution = logits.flatten(2).log_softmax(-1).reshape_as(logits)
    values = F.grid_sample(distribution, grid[:, :, None], align_corners=False)
    logp = values.squeeze(-1).transpose(1, 2).gather(2, color.long().clamp(0, 1)[..., None])
    return -(logp.squeeze(-1)[valid] * weight[valid]).sum() / weight[valid].sum()
