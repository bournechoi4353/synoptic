import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
    import cv2
except ModuleNotFoundError:
    torch = None
else:
    from synoptic.sft_experiment import augment, experiment, CURIE, HOPPER, SAN_DIEGO
    from synoptic.sft_score import proposals


@unittest.skipIf(torch is None, "requires torch and OpenCV")
class ExperimentTests(unittest.TestCase):
    def test_empty_and_duplicate_proposals(self):
        xy = torch.tensor([[1., 2.], [1.5, 2.], [4., 5.]])
        logits = torch.tensor([[[4., 3., 2., 1.]], [[0., 0., 0., 3.]]]).expand(-1, 6, -1)
        peaks, absent = proposals(logits, xy)
        self.assertEqual([p.x_m for p in peaks], [1., 4.])
        self.assertEqual(absent, [])
        with self.assertRaises(ValueError):
            list(proposals(logits, xy[:1]))

    def test_camera_moves_pixels_and_calibration_together(self):
        rgb = torch.zeros(3, 4, 1, 3, 60, 100, dtype=torch.uint8)
        rgb[..., 23, 31] = 255
        h = torch.eye(3).expand(3, 4, 1, 3, 3)
        images, matrices = augment(rgb, h, torch.Generator().manual_seed(42))
        self.assertTrue(torch.equal(images[:, 0], images[:, -1]))
        self.assertTrue(torch.equal(matrices[:, 0], matrices[:, -1]))
        for image, matrix in zip(images[:, 0, 0, 0], matrices[:, 0, 0]):
            y, x = divmod(image.argmax().item(), 100)
            self.assertLess((matrix @ torch.tensor([31., 23., 1.]) - torch.tensor([x,y,1])).norm(), 1)

    @patch("synoptic.sft_experiment.load")
    def test_paired_training_and_empty_evidence(self, load):
        load.return_value = (torch.randint(256, (4,1,3,24,24), dtype=torch.uint8),
                             torch.eye(3), [[34]] * 4, {"index": [[1,2,3,4]]})
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "run"
            experiment(None, out, 1, device="cpu")
            self.assertEqual([c.args[2] for c in load.call_args_list], [SAN_DIEGO, HOPPER, CURIE])
            self.assertEqual(len(list(out.glob("*.pt"))), 3)
            for path in out.glob("*.pt"):
                checkpoint = torch.load(path, weights_only=True)
                self.assertNotIn(CURIE, checkpoint["train"])
                self.assertEqual(len(checkpoint["logits"]), 4)
            experiment(None, out / "fine", 1, device="cpu", scale=2, fine=True, arms=("multi",))
            self.assertEqual(load.call_args.kwargs["scale"], 2)
            checkpoint = torch.load(out / "fine/multi-42.pt", weights_only=True)
            self.assertEqual(checkpoint["logits"].shape, (4, 6, 2113))
            load.return_value[2][:] = [[]] * 4
            with self.assertRaisesRegex(ValueError, "targets"):
                experiment(None, out / "empty", 1, device="cpu")
