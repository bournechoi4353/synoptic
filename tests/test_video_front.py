import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from synoptic import video_front as front


class VideoFrontTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.directory = self.root / "calibrations"
        self.directory.mkdir()
        self.views = dict(main=dict(crop=[0, 0, 120, 40]),
                          corner_right=dict(crop=[60, 45, 60, 35], masks=[[0, 0, 5, 5]]),
                          corner_left=dict(crop=[0, 45, 60, 35]))
        layout = dict(event_key="event", frame_size=[120, 80], cameras=self.views)
        (self.directory / "composite_layout_event.json").write_text(json.dumps(layout))
        for name, view in self.views.items():
            record = dict(calibration=dict(image_size=view["crop"][2:]),
                          rejected=name == "corner_left")
            (self.directory / f"calibration_event_{name}__1.json").write_text(json.dumps(record))
        self.cap = Mock()
        self.image = Mock(shape=(80, 120, 3))
        self.image.__getitem__ = Mock(return_value="crop")
        self.cap.read.return_value = True, self.image
        cv2 = Mock()
        cv2.VideoCapture.return_value = self.cap
        modules = patch.dict("sys.modules", cv2=cv2)
        modules.start()
        self.addCleanup(modules.stop)
        self.cal = Mock()
        self.cal.image_to_field.return_value = (6., 3.)
        self.detector = Mock(return_value=[[
            SimpleNamespace(xyxy=[1, 2, 31, 32], bumper_xyxy=[5, 20, 25, 30],
                            conf=.9, alliance="red"),
            SimpleNamespace(xyxy=[70, 48, 84, 65], bumper_xyxy=None, conf=.6, alliance=None)
        ]])
        self.project = Mock(return_value=(2., 4.))
        self.para = Mock(return_value=[([10, 5, 20, 15], "blue", .7)])

        def models(crab, views):
            return self.detector, self.project, {
                name: (v, self.cal, self.para) for name, (v, _) in views.items()}
        loader = patch.object(front, "_models", models)
        loader.start()
        self.addCleanup(loader.stop)

    def run_frames(self, indices):
        return list(front.frames(Path("video.mp4"), self.root, self.root, indices))

    def test_fresh_views_and_source_indices(self):
        samples = self.run_frames([100, 103, 2])
        self.assertEqual([i for i, _, _ in samples], [100, 103, 2])
        self.assertEqual(self.cap.set.call_count, 2)
        self.assertEqual(self.cap.grab.call_count, 2)
        self.assertEqual(self.detector.call_count, 3)
        self.assertEqual(self.para.call_count, 6)
        self.project.assert_called_with(2, (15, 30))
        self.cal.image_to_field.assert_called_with((17, 20))
        _, image, rows = samples[0]
        self.assertIs(image, self.image)
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[1]["bumper_box"], [5, 20, 25, 30])
        self.assertEqual(rows[1]["x"], 2.)
        self.assertEqual(rows[2], dict(engine="para", camera="corner_right",
                                      box=[70, 50, 80, 60], bumper_box=[70, 50, 80, 60],
                                      x=6., y=3., score=.7, alliance="blue"))
        self.assertIsNone(rows[3]["alliance"])
        self.cap.release.assert_called_once()

    def test_no_fabricated_projection_or_masked_rows(self):
        self.project.return_value = None
        self.para.return_value = [([1, 1, 4, 4], "red", .8)]
        self.cal.image_to_field.side_effect = [None, (float("nan"), 1.)]
        self.assertEqual(self.run_frames([0])[0][2], [])

    def test_missing_main_and_decode_failure(self):
        self.cap.read.return_value = False, None
        with self.assertRaisesRegex(OSError, "frame 0"):
            self.run_frames([0])
        self.cap.release.assert_called_once()
        (self.directory / "calibration_event_main__1.json").unlink()
        with self.assertRaisesRegex(ValueError, "main"):
            self.run_frames([0])
        self.assertEqual(self.run_frames([]), [])

    def test_invalid_sample_or_frame_geometry(self):
        with self.assertRaisesRegex(ValueError, "negative"):
            self.run_frames([-1])
        self.image.shape = (720, 1280, 3)
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            self.run_frames([1])
        self.detector.assert_not_called()
        self.cap.release.assert_called_once()
