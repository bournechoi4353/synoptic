import tempfile
import unittest
from pathlib import Path

try:
    import torch
    from synoptic.sft_profile import BumperPyramid, profile
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "requires torch and OpenCV")
class ProfileTests(unittest.TestCase):
    def test_invalid_requests_before_cuda(self):
        for paths, batch, repeats in (([], 1, 1), ([None], 0, 1), ([None], 1, 0)):
            with self.assertRaises(ValueError):
                profile(paths, batch, repeats)

    def test_single_and_ensemble(self):
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ("a.pt", "b.pt")]
            for path in paths:
                torch.save(dict(model=BumperPyramid().state_dict()), path)
            result = profile(paths, batch=1, repeats=2)
            self.assertEqual([(r["models"], r["mirror"]) for r in result["results"]],
                             [(1, False), (1, True), (2, False), (2, True)])
            for row in result["results"]:
                self.assertGreater(row["peak_allocated_bytes"], 0)
                self.assertLessEqual(row["min_ms"], row["median_ms"])
                self.assertLessEqual(row["median_ms"], row["max_ms"])
            with self.assertRaises(ValueError):
                profile(paths[:1] * 2)
