"""Anonymous robot slots over a sequence of fused field grids."""

import torch
from torch import nn


class FieldTransformer(nn.Module):
    def __init__(self, channels, width=32):
        super().__init__()
        self.cell = nn.Linear(channels, width)
        self.position = nn.Linear(2, width, bias=False)
        self.queries = nn.Parameter(torch.randn(6, width))
        # An unmasked zero key/value keeps even empty frames and clips safe.
        self.spatial = nn.MultiheadAttention(width, 1, batch_first=True, add_zero_attn=True)
        self.time = nn.Linear(1, width, bias=False)
        self.temporal = nn.MultiheadAttention(width, 1, batch_first=True, add_zero_attn=True)
        self.readout = nn.Linear(width, width)
        self.absent = nn.Linear(width, 1)

    def forward(self, tokens, support, xy):
        """Map [B,T,N,C], bool [B,T,N] and meters [N,2] to six slots, absent last."""
        b, t, n, _ = tokens.shape
        cells = self.cell(tokens.masked_fill(~support[..., None], 0)) + self.position(xy.to(tokens))
        keys = cells.flatten(0, 1)
        queries = self.queries.expand(b * t, -1, -1)
        context, _ = self.spatial(queries, keys, keys, key_padding_mask=~support.flatten(0, 1),
                                  need_weights=False)

        slots = (queries + context).reshape(b, t, 6, -1).transpose(1, 2).flatten(0, 1)
        times = torch.linspace(0, 1, t, device=tokens.device, dtype=tokens.dtype)
        sequence = slots + self.time(times[:, None])
        missing = ~support.any(-1).repeat_interleave(6, dim=0)
        history, _ = self.temporal(sequence, sequence, sequence, key_padding_mask=missing,
                                   need_weights=False)
        slots = (slots + history).reshape(b, 6, t, -1).transpose(1, 2)
        scores = self.readout(slots) @ cells.transpose(-1, -2) / cells.size(-1) ** 0.5
        scores = scores.masked_fill(~support.unsqueeze(2), torch.finfo(scores.dtype).min)
        return {"logits": torch.cat((scores, self.absent(slots)), dim=-1)}
