import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import cv2
except ModuleNotFoundError:
    cv2 = None
else:
    from synoptic.sft_archive import pair_boxes, eligible, cache_video


@unittest.skipIf(cv2 is None, "requires OpenCV")
class ArchiveTests(unittest.TestCase):
    def test_restrict_source(self):
        self.assertTrue(eligible(Path("2026hop/2026hop_qm1.mp4")))
        for video in ("2026hop/2026hop_qm45.mp4", "2026cur/2026cur_qm1.mp4",
                      "2026hop/2026cur_qm1.mp4", "2026hop/2026hop_qm045.mp4"):
            self.assertFalse(eligible(Path(video)))

    def test_pairing(self):
        a = [100, 110, 150, 140, .9, 3]
        b = [100, 110, 150, 140, .9, 2]
        points = pair_boxes([a, a], [b, b])
        self.assertEqual(len(points), 1)
        self.assertEqual(points[0][0], 62.25)
        self.assertEqual(points[0][2], 0)
        self.assertFalse(pair_boxes([a], [[110, 250, 180, 260, .9, 2]]))
        self.assertFalse(pair_boxes([b], [a]))

    @patch("synoptic.sft_archive.sample")
    def test_atomic_cache_and_resume(self, sample):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "2026hop"
            root.mkdir()
            video = root / "2026hop_qm1.mp4"
            video.touch()
            sample.return_value = [(i, np.zeros((469,1280,3), np.uint8)) for i in (100,160)]
            with self.assertRaises(ValueError):
                cache_video(video, root, 2, lambda b: [[], []], {})
            self.assertFalse(list(root.glob("*.npz")))
            result = cache_video(video, root, 2, lambda b: [[], [[1,2,0,.9,3,4]]], {})
            self.assertEqual(result, dict(frames=1, targets=1))
            with np.load(video.with_suffix(".npz"), allow_pickle=False) as data:
                self.assertEqual(data["indices"].tolist(), [160])
                self.assertEqual(len(json.loads(str(data["labels"]))), 1)
            self.assertEqual(cache_video(video, root, 2, None, {}), "cached")
            video.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "incompatible"):
                cache_video(video, root, 2, None, {})
