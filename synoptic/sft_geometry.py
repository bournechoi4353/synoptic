"""Project camera feature maps onto a common field grid."""


def project_views(features, homographies, valid, xy):
    """Average supported views of [B,T,V,C,H,W] at [N,2] field points.

    Homographies map meters to zero-based pixel centers. Return [B,T,N,C]
    tokens (zero where absent) and a boolean [B,T,N] support mask.
    """
    import torch
    import torch.nn.functional as F

    b, t, v, c, h, w = features.shape
    n = xy.shape[0]
    maps = features.to(dtype=torch.promote_types(features.dtype, torch.float32))
    points = F.pad(xy.to(maps), (0, 1), value=1)
    projected = points @ homographies.to(maps).transpose(-1, -2)
    depth = projected[..., 2]
    keep = valid.to(maps.device)[..., None] & torch.isfinite(projected).all(-1) & (depth != 0)
    pixels = projected[..., :2] / depth.masked_fill(~keep, 1)[..., None]
    size = maps.new_tensor([w, h])
    keep = keep & ((pixels >= 0) & (pixels <= size - 1)).all(-1)

    # Half-pixel normalization also handles singleton feature dimensions.
    grid = (2 * pixels + 1) / size - 1
    grid = grid.masked_fill(~keep[..., None], 0)
    samples = F.grid_sample(
        maps.flatten(0, 2), grid.reshape(b * t * v, n, 1, 2),
        mode="bilinear", align_corners=False, padding_mode="border",
    ).reshape(b, t, v, c, n).transpose(-1, -2)
    keep = keep & torch.isfinite(samples).all(-1)
    count = keep.sum(2)
    total = samples.masked_fill(~keep[..., None], 0).sum(2)
    fused = total / count.clamp_min(1)[..., None]
    if features.is_floating_point():
        fused = fused.to(features.dtype)
    return fused, count > 0
