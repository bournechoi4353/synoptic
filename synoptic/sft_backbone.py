"""Compact residual feature pyramid and image-space bottom-center distillation."""

import torch
from torch import nn
from torch.nn import functional as F

from .sft_geometry import project_views

def obstruct(images, generator=None):
    """Opaque vertical posts shared by RGB and plate, independent of targets.

    Without an RNG use the fixed replay challenge, identical across batches.
    """
    if images.ndim != 4 or images.shape[1] not in (3, 6) or images.dtype != torch.uint8:
        raise ValueError("expected RGB bytes or paired RGB bytes")
    x = torch.arange(images.shape[-1], device=images.device)
    if generator is None:
        return images.masked_fill((x - 42) % 96 < 12, 96)
    def draw(low, high):
        return torch.randint(low, high, (len(images), 1, 1, 1), device=images.device,
                             generator=generator)
    posts = (x + draw(0, 144)) % draw(80, 145) < draw(5, 17)
    return torch.where(posts & draw(0, 2).bool(), draw(32, 193).byte(), images)


def background_plate(frames, samples=31):
    """Offline reference from up to 31 evenly spaced samples of one main crop."""
    if not 1 <= samples <= 31:
        raise ValueError("expected 1 to 31 background samples")
    if (frames.ndim != 4 or frames.shape[1] != 3 or frames.dtype != torch.uint8
            or not len(frames)):
        raise ValueError("expected nonempty RGB recording")
    indices = torch.linspace(0, len(frames)-1, min(samples, len(frames)),
                             device=frames.device).round().long()
    return frames[indices].median(0, keepdim=True).values


class HaarStem(nn.Module):
    """Keep subpixel edge polarity through the first downsampling step."""

    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(block(12, 24), Residual(24))

    @staticmethod
    def bands(images):
        h, w = images.shape[-2:]
        if h % 2 or w % 2:
            images = F.pad(images, (0, w % 2, 0, h % 2), mode="replicate")
        a, b, c, d = F.pixel_unshuffle(images, 2).unflatten(1, (3, 4)).unbind(2)
        # Orthonormal 2x2 Haar transform: DC, column, row, diagonal.
        return torch.cat((a+b+c+d, a-b+c-d, a+b-c-d, a-b-c+d), 1) * .5

    def forward(self, images):
        return self.encode(self.bands(images))


class ForegroundStem(nn.Module):
    """Encode signed and absolute deviations from the recording background."""

    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(block(6, 24, 2), Residual(24))

    def forward(self, rgb, background):
        if (background is None or background.dtype != rgb.dtype or background.ndim != 4
                or background.shape[1:] != rgb.shape[1:] or len(background) not in (1, len(rgb))):
            raise ValueError("missing or incompatible RGB background")
        delta = (rgb.float() - background.float()) / 255
        return self.encode(torch.cat((delta, delta.abs()), 1))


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


class StripMixer(nn.Module):
    """Inception-style local and long-axis mixing with global response normalization."""

    def __init__(self, width):
        super().__init__()
        self.branch = width // 8
        self.filters = nn.ModuleList(
            nn.Conv2d(self.branch, self.branch, (h, w), padding=(h//2, w//2),
                      groups=self.branch, bias=False)
            for h, w in ((3, 3), (1, 11), (11, 1)))
        self.expand = nn.Sequential(nn.BatchNorm2d(width), nn.Conv2d(width, width*4, 1), nn.GELU())
        self.scale = nn.Parameter(torch.zeros(1, width*4, 1, 1))
        self.bias = nn.Parameter(torch.zeros_like(self.scale))
        self.project = nn.Sequential(nn.Conv2d(width*4, width, 1, bias=False), nn.BatchNorm2d(width))

    def forward(self, x):
        n = self.branch
        bypass, *parts = x.split((x.shape[1]-3*n, n, n, n), 1)
        local = [layer(part) for layer, part in zip(self.filters, parts)]
        features = self.expand(torch.cat([bypass, *local], 1))
        response = torch.linalg.vector_norm(features.float(), dim=(-2, -1), keepdim=True)
        relative = response / (response.mean(1, keepdim=True) + 1e-6)
        gated = features * (1 + self.scale * relative) + self.bias
        return F.silu(x + self.project(gated.to(features.dtype)))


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
    if kind == "strip":
        return StripMixer(96), StripMixer(96)
    if kind == "axial":
        return Axial(96, False), Axial(96, True)
    if kind == "wide":
        return WideKernel(96), WideKernel(96)
    if kind != "residual":
        raise ValueError("unknown pyramid stage")
    return Residual(96), Residual(96)


class FrozenPatches(nn.Module):
    """Fuse frozen DINOv2 register-model patch tokens into the stride-eight stream."""

    def __init__(self, config, layers=()):
        super().__init__()
        from transformers import Dinov2WithRegistersConfig, Dinov2WithRegistersModel
        cfg = Dinov2WithRegistersConfig.from_dict(config)
        self.layers = () if layers is None else tuple(layers)
        invalid = any(type(i) is not int or not 0 < i < cfg.num_hidden_layers for i in self.layers)
        if invalid or len(set(self.layers)) != len(self.layers):
            raise ValueError("expected distinct intermediate DINO block numbers")
        self.encoder = Dinov2WithRegistersModel(cfg).requires_grad_(False).eval()
        self.adapter = nn.Sequential(nn.Conv2d(cfg.hidden_size * (1 + len(self.layers)), 48, 1, bias=False),
                                     nn.BatchNorm2d(48))
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[:, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[:, None, None])

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, rgb, size):
        p = self.encoder.config.patch_size
        h, w = rgb.shape[-2:]
        with torch.no_grad():
            x = (rgb.float() / 255 - self.mean) / self.std
            x = F.pad(x, (0, -w % p, 0, -h % p), mode="replicate")
            rows, cols = x.shape[-2] // p, x.shape[-1] // p
            states = self.encoder(x, output_hidden_states=bool(self.layers))
            start = 1 + self.encoder.config.num_register_tokens
            tokens = states.last_hidden_state[:, start:]
            if self.layers:
                intermediate = [F.layer_norm(states.hidden_states[i][:, start:], (tokens.shape[-1],))
                                for i in self.layers]
                tokens = torch.cat([*intermediate, tokens], -1)
            patches = tokens.transpose(1, 2).reshape(len(x), -1, rows, cols)
        # Align patch centers to convolution centers (8*j, 8*i), not padded edges.
        y, x = [torch.arange(n, device=rgb.device) * 8 + .5 for n in size]
        grid = torch.stack(torch.meshgrid(2*x/(cols*p)-1, 2*y/(rows*p)-1, indexing="xy"), -1)
        return F.grid_sample(self.adapter(patches).float(), grid.expand(len(rgb), -1, -1, -1),
                             padding_mode="border", align_corners=False)


class GuidedLift(nn.Module):
    """Sample four groups of coarse channels at fine-detail-guided offsets."""

    def __init__(self):
        super().__init__()
        self.shift = nn.Conv2d(96, 8, 1)
        nn.init.zeros_(self.shift.weight)
        nn.init.zeros_(self.shift.bias)

    def forward(self, coarse, fine):
        b, _, h, w = fine.shape
        rows, cols = coarse.shape[-2:]
        nearest = F.interpolate(coarse, size=(h, w), mode="nearest")
        offset = self.shift(torch.cat((nearest, fine), 1)).float().tanh()
        offset = offset.reshape(b*4, 2, h, w).movedim(1, -1)
        # Strided convolution centers are at even indices, including odd-sized maps.
        y, x = torch.meshgrid(torch.arange(h, device=fine.device),
                              torch.arange(w, device=fine.device), indexing="ij")
        pos = torch.stack((x, y), -1) * .5 + offset
        grid = (2*pos + 1) / pos.new_tensor([cols, rows]) - 1
        result = F.grid_sample(coarse.float().reshape(b*4, 12, rows, cols), grid,
                               padding_mode="border", align_corners=False)
        return result.reshape(b, 48, h, w).to(fine.dtype)


class PlateGate(nn.Module):
    """Learn local foreground reliability; keep a full appearance path."""

    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(nn.Conv2d(48, 12, 1), nn.SiLU(),
                                   nn.Conv2d(12, 1, 3, padding=1))
        nn.init.zeros_(self.score[-1].bias)
        nn.init.zeros_(self.score[-1].weight)

    def forward(self, appearance, difference):
        weight = self.score(torch.cat((appearance, difference), 1)).sigmoid()
        return appearance + (2 * weight) * difference


class BumperPyramid(nn.Module):
    """Spatially aligned stride-four features; bottom-center logits for blue and red."""

    def __init__(self, stride=4, context=False, detail=False, mixer="residual", center=False,
                 exchange=False, dino_config=None, guided=False, dino_layers=(), dual=False,
                 foreground=False, haar=False, plate_gate=False):
        super().__init__()
        if plate_gate and not foreground:
            raise ValueError("plate gate requires foreground")
        if stride not in (2, 4):
            raise ValueError("expected output stride two or four")
        self.stride = stride
        self.center = center
        if dual and center:
            raise ValueError("dual anchors require a bottom primary head")
        self.dual = dual
        if detail and stride != 2:
            raise ValueError("detail fusion requires stride two")
        self.fine = nn.Sequential(block(3, 24, 2), block(24, 48, 2), Residual(48))
        self.coarse = nn.Sequential(block(48, 96, 2), *stage(mixer),
                                    nn.Conv2d(96, 48, 1))
        if dino_layers and dino_config is None:
            raise ValueError("intermediate layers require DINO")
        self.patches = FrozenPatches(dino_config, dino_layers) if dino_config is not None else None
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
        self.lift = GuidedLift() if guided else None
        self.foreground = ForegroundStem() if foreground else None
        self.plate_gate = PlateGate() if plate_gate else None
        self.haar = HaarStem() if haar else None
        if dual:
            width = self.head.in_channels
            self.center_head = nn.Sequential(Residual(width), nn.Conv2d(width, self.head.out_channels, 1))

    @classmethod
    def restore(cls, checkpoint, device):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = cls(**state.get("architecture", {}))
        model.load_state_dict(state["model"])
        return model.to(device).eval()

    def features(self, rgb, background=None):
        if rgb.ndim != 4 or rgb.dtype != torch.uint8 or rgb.shape[1] != 3:
            raise ValueError("expected [images,3,height,width] RGB bytes")
        images = rgb.float() / 255
        stem = self.fine[0](images)
        if self.haar is not None:
            stem = stem + self.haar(images)
        if self.foreground is not None:
            difference = self.foreground(rgb, background)
            stem = (stem + difference if self.plate_gate is None else
                    self.plate_gate(stem, difference))
        fine = self.fine[2](self.fine[1](stem))
        coarse = self.coarse(fine)
        if self.patches is not None:
            coarse = coarse + self.patches(rgb, coarse.shape[-2:])
        if self.context is not None:
            coarse = coarse + F.interpolate(self.context(coarse), size=coarse.shape[-2:], mode="nearest")
        if self.exchange:
            high = self.high(fine + F.interpolate(coarse, size=fine.shape[-2:], mode="nearest"))
            coarse = self.low(coarse + self.down(high))
            fine = high
        context = (self.lift(coarse, fine) if self.lift is not None else
                   F.interpolate(coarse, size=fine.shape[-2:], mode="nearest"))
        merged = self.merge(torch.cat((fine, context), 1))
        if self.detail is None:
            return merged
        up = self.up(merged)[..., :stem.shape[-2], :stem.shape[-1]]
        return self.detail(torch.cat((stem, up), 1))

    def forward(self, rgb, *, anchors=False, background=None):
        features = self.features(rgb, background)
        logits = self.head(features).float()
        if anchors:
            if not self.dual:
                raise ValueError("expected dual anchor checkpoint")
            logits = torch.cat((logits, self.center_head(features).float()), 1)
        if self.stride == 2 and self.detail is None:
            # Four learned phases per color at (0,0), (2,0), (0,2), (2,2).
            h, w = rgb.shape[-2:]
            return F.pixel_shuffle(logits, 2)[..., :(h+1)//2, :(w+1)//2]
        return logits

    def field_scores(self, rgb, matrices, xy, *, background=None):
        """Single rectified main camera. No identity, count or visibility inference."""
        if self.center or self.dual:
            raise ValueError("box center checkpoint requires silhouette projection")
        logits = self(rgb, background=background)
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
