import unittest
import itertools
import tempfile
from pathlib import Path
from unittest.mock import patch

try:
    import torch
    import cv2
except ModuleNotFoundError:
    torch = None
else:
    from synoptic.sft_pilot import VideoFieldTransformer, consensus, partial_loss
    from synoptic.sft_pilot import cross_event, matched_losses, CURIE, SAN_DIEGO


@unittest.skipIf(torch is None, "requires torch and OpenCV")
class PilotTests(unittest.TestCase):
    def test_batched_matches_reference(self):
        logits = torch.randn(2, 4, 6, 8)
        support = [True] * 6 + [False]
        labels = [list(range(n)) for n in range(7)] + [[6, 1, 1]]
        perms = {n: torch.tensor(list(itertools.permutations(range(6), n))) for n in range(1, 7)}
        expected = partial_loss(dict(logits=logits, support=torch.tensor(support).expand(2, 4, 7)), labels)
        torch.testing.assert_close(matched_losses(logits, labels, support, perms).mean(), expected)
        self.assertIsNone(matched_losses(logits, [[6]] * 8, support, perms))

    @patch("synoptic.sft_pilot.load")
    def test_cross_event_checkpoint(self, load):
        load.return_value = (torch.zeros(4, 1, 3, 16, 16, dtype=torch.uint8),
                             torch.eye(3), [[0]] * 4, {})
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "pilot"
            cross_event(None, output, 1, device="cpu")
            self.assertEqual([c.args[2] for c in load.call_args_list], [CURIE, SAN_DIEGO])
            self.assertTrue((output / "epoch-1.pt").is_file())
            with self.assertRaises(FileExistsError):
                cross_event(None, output, 1, device="cpu")

    def test_teacher_agreement(self):
        a = dict(camera="main", engine="para", alliance="red", score=.9, x=1., y=2.)
        b = dict(a, engine="crab")
        self.assertEqual(consensus([a, b, b]), [(1., 2.)])
        for change in (dict(alliance="blue"), dict(score=.1), dict(x=2.), dict(camera="corner")):
            self.assertFalse(consensus([a, dict(b, **change)]))

    def test_video_gradient_and_missing_targets(self):
        model = VideoFieldTransformer()
        rgb = torch.randint(256, (1, 2, 1, 3, 16, 16), dtype=torch.uint8)
        out = model(rgb, torch.eye(3).expand(1, 2, 1, 3, 3),
                    torch.tensor([[[True], [False]]]), torch.tensor([[0., 0.], [4., 4.]]))
        self.assertIsNone(partial_loss(out, [[], [0]]))
        loss = partial_loss(out, [[0, 1], []])
        loss.backward()
        self.assertGreater(model.encoder[0].weight.grad.norm().item(), 0)
        with self.assertRaises(ValueError):
            model(rgb.float(), None, None, None)

    def test_distinct_assignment(self):
        logits = torch.zeros(1, 1, 6, 3)
        logits[:, :, 1:, 2] = 20
        out = dict(logits=logits, support=torch.ones(1, 1, 2, dtype=torch.bool))
        self.assertGreater(partial_loss(out, [[0, 1]]).item(), 9)
