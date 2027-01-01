import unittest

try:
    import torch
except ImportError:
    torch = None
else:
    from synoptic.sft_temporal import FieldTransformer


@unittest.skipIf(torch is None, "requires PyTorch")
class FieldTransformerTests(unittest.TestCase):
    def test_support_and_empty_clip(self):
        model = FieldTransformer(3)
        tokens = torch.randn(2, 2, 3, 3)
        xy = torch.randn(3, 2)
        support = torch.zeros(2, 2, 3, dtype=torch.bool)
        support[0, 0, :2] = True
        tokens[~support] = float("nan")
        logits = model(tokens, support, xy)["logits"]
        self.assertEqual(logits.shape, (2, 2, 6, 4))
        self.assertTrue(torch.isfinite(logits).all())
        probabilities = logits.softmax(-1)
        self.assertTrue((probabilities[..., 2] == 0).all())
        self.assertTrue((probabilities[..., -1][~support.any(-1)] == 1).all())
        self.assertTrue((probabilities[0, 0, :, :2] > 0).all())

    def test_both_temporal_directions(self):
        model = FieldTransformer(2, width=8)
        tokens = torch.randn(1, 3, 2, 2, requires_grad=True)
        support = torch.ones(1, 3, 2, dtype=torch.bool)
        logits = model(tokens, support, torch.eye(2))["logits"]
        gradient, = torch.autograd.grad(logits[0, 1, 0, 0], tokens)
        self.assertTrue((gradient.abs().sum(dim=(-1, -2)) > 0).all())
