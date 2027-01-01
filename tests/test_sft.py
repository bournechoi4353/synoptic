import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from synoptic.sft import SynopticFieldTransformer


@unittest.skipIf(torch is None, "requires PyTorch")
class SFTTests(unittest.TestCase):
    def setUp(self):
        self.model = SynopticFieldTransformer(2, width=8).eval()
        self.features = torch.randn(1, 3, 2, 2, 3, 3)
        self.matrices = torch.eye(3).repeat(1, 3, 2, 1, 1)
        self.valid = torch.tensor([[[True, True], [True, False], [False, False]]])
        self.xy = torch.tensor([[1., 0.], [0., 1.], [3., 0.]])

    def test_outage_and_invalid_camera_isolation(self):
        def run():
            return self.model(self.features, self.matrices, self.valid, self.xy)

        result = run()
        self.assertEqual(result["support"].tolist(), [[[True, True, False]] * 2 + [[False] * 3]])
        probs = result["logits"].softmax(-1)
        self.assertEqual(probs.shape, (1, 3, 6, 4))
        self.assertTrue((probs[:, 2, :, -1] == 1).all())
        self.assertTrue((probs[..., 2] == 0).all())
        self.features[~self.valid] = float("nan")
        torch.testing.assert_close(run()["logits"], result["logits"])

    def test_reject_broadcast_calibration_and_invalid_grid(self):
        with self.assertRaisesRegex(ValueError, "homography"):
            self.model(self.features, self.matrices[:, :1], self.valid, self.xy)
        self.xy[0, 1] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            self.model(self.features, self.matrices, self.valid, self.xy)
