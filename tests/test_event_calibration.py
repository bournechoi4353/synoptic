from dataclasses import asdict, dataclass
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from synoptic.event_calibration import EventCalibration
from synoptic.parallax import calibrate


@dataclass
class Camera:
    image_size: tuple = (935, 337)
    field_season: str = "season"
    masks: tuple = ()
    crop_region: tuple = None

    def to_json(self):
        return asdict(self)

    @classmethod
    def from_json(cls, data):
        return cls(**data)


@dataclass
class Config:
    drift_max_m: float = .10
    window: tuple = (18, 190)
    min_tags: int = 3
    jev_verify: bool = False


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.field = SimpleNamespace(season="season", tag_family="tag36h11")
        self.app = Mock()
        self.app.FieldModel.load.return_value = self.field
        self.app.field_store.load_versions.return_value = []
        self.app.field_store.CameraCalibration = Camera
        self.app._auto_calib_cfg.return_value = Config()
        self.solver = self.app.auto_calibrate
        self.solver.verify_min_tags.return_value = 2
        self.solver.validate_across_window.return_value = dict(frames=5, worst_m=.06, verify_gate_tags=2)
        self.solver.run_camera.return_value = SimpleNamespace(record={"status": "ready"}, calibration=Camera())
        self.view = SimpleNamespace(crop=(985, 743, 935, 337), masks=())
        self.layout = {"corner_right": self.view}
        self.app._auto_calib_layout.return_value = {"main": None, **self.layout}
        self.first = self.cache()
        self.run_pass(self.first)

    def cache(self, event="2026cur", n=1):
        match = dict(event_key=event, match_key=f"{event}_qm{n}", field_m=[16.541, 8.069])
        return EventCalibration(self.out / "cache", match, f"hash{n}")

    def run_pass(self, cache):
        return calibrate(self.app, "video", cache.match["match_key"], self.out,
                         corners_only=True, event_cache=cache)

    def test_read_across_matches_rechecks_tags_with_fresh_masks(self):
        cache = self.cache(n=2)
        self.view.crop = (985, 743, 931, 337)
        self.view.masks = ((4, 3, 2, 1),)
        self.assertEqual(self.run_pass(cache), ["corner_right"])
        self.assertEqual(cache.report["reused"], ["corner_right"])
        self.assertEqual(cache.report["checks"]["corner_right"]["source_match"], "2026cur_qm1")
        self.assertEqual(self.solver.run_camera.call_count, 1)
        self.solver.validate_across_window.assert_called_once()
        used = self.app.field_store.save_version.call_args.args[2]
        self.assertEqual(used.image_size, (931, 337))
        self.assertEqual(used.masks, list(self.view.masks))

    def test_wrong_origin_size_or_event_is_never_reused(self):
        for crop, event in [((985, 743, 935, 337), "2026hop"),
                            ((986, 743, 935, 337), "2026cur"),
                            ((985, 743, 941, 337), "2026cur")]:
            self.view.crop = crop
            cache = self.cache(event, 2)
            self.assertFalse(cache.restore(self.app, "video", self.field, self.layout)[0])
        self.solver.validate_across_window.assert_not_called()

    def test_insufficient_evidence_and_drift_trigger_fresh_solve(self):
        for frames, tags, error in [(1, 2, .04), (3, 1, .05), (5, 2, .11)]:
            self.solver.validate_across_window.return_value = dict(
                frames=frames, worst_m=error, verify_gate_tags=tags)
            cache = self.cache(n=2)
            self.run_pass(cache)
            self.assertEqual(cache.report["solved"], ["corner_right"])
            self.assertFalse(cache.report["reused"])
        self.assertEqual(self.solver.run_camera.call_count, 4)

    def test_corrupt_file_or_edited_values_force_solve(self):
        doc = json.loads(self.first.path.read_bytes())
        doc["cameras"]["corner_right"]["calibration"]["image_size"][0] += 1
        for bad in ("{", json.dumps(doc)):
            self.first.path.write_text(bad)
            cache = self.cache(n=2)
            self.run_pass(cache)
            self.assertTrue(cache.report["invalid"])
            self.assertEqual(cache.report["solved"], ["corner_right"])

    def test_missing_view_only_skipped_on_identical_video(self):
        layout = dict(self.layout, corner_left=self.view)
        cached = self.cache()
        cached.restore(self.app, "video", self.field, layout)
        cached.save({"corner_right": Camera()}, {"corner_right": [dict(window=(18, 190))]})
        again = self.cache()
        self.assertEqual(again.restore(self.app, "video", self.field, layout)[1], {"corner_left"})
        other = self.cache(n=2)
        self.assertFalse(other.restore(self.app, "video", self.field, layout)[1])
