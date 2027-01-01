"""Experimental field transformer for short synchronized feature clips."""

import torch
from torch import nn

from .sft_geometry import project_views
from .sft_temporal import FieldTransformer


class SynopticFieldTransformer(nn.Module):
    """Untrained anonymous slot model, independent of the event worker."""

    def __init__(self, channels, width=32):
        super().__init__()
        self.transformer = FieldTransformer(channels, width)

    def forward(self, features, homographies, valid, xy):
        """Project [B,T,V,C,H,W] maps and score N field cells plus absence.

        Homographies [B,T,V,3,3] map field meters to feature pixels.
        Support means camera coverage only, not evidence of a robot.
        """
        if features.ndim != 6 or min(features.shape) < 1:
            raise ValueError("expected nonempty [B,T,V,C,H,W] features")
        views = features.shape[:3]
        if homographies.shape != (*views, 3, 3) or valid.shape != views or valid.dtype != torch.bool:
            raise ValueError("each camera frame needs a homography and a boolean validity flag")
        if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not torch.isfinite(xy).all():
            raise ValueError("expected finite [N,2] field coordinates")
        tokens, support = project_views(features, homographies, valid, xy)
        result = self.transformer(tokens.to(self.transformer.queries.dtype), support, xy)
        return {**result, "support": support}


class VideoFieldTransformer(nn.Module):
    """Shared stride-four encoder for RGB clips and image-pixel homographies."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 12, 5, stride=2, padding=2), nn.GroupNorm(3, 12), nn.GELU(),
            nn.Conv2d(12, 24, 3, stride=2, padding=1), nn.GroupNorm(4, 24), nn.GELU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.GroupNorm(4, 24), nn.GELU(),
        )
        self.field = SynopticFieldTransformer(24)

    def forward(self, rgb, homographies, valid, xy):
        """rgb: uint8 [batch,time,view,3,height,width] at calibrated resolution."""
        if rgb.ndim != 6 or rgb.shape[3] != 3 or rgb.dtype != torch.uint8:
            raise ValueError("expected uint8 RGB clips")
        maps = self.encoder(rgb.flatten(0, 2).float() / 255)
        # Odd kernels with symmetric padding put feature center i at pixel 4*i.
        scale = maps.new_tensor([.25, .25, 1.])
        return self.field(maps.unflatten(0, rgb.shape[:3]),
                          homographies.to(maps) * scale[:, None], valid, xy)
