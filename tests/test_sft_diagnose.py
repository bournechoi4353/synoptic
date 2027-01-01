import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

from synoptic.sft_diagnose import audit, diagnose, pool


@unittest.skipIf(sys.version_info < (3, 10), "contract requires Python 3.10")
class DiagnosisTests(unittest.TestCase):
    roster = dict(blue=[1, 2, 3], red=[4, 5, 6])

    def test_pool_uses_visible_denominator_even_for_empty_predictions(self):
        robot = SimpleNamespace(x_m=1., y_m=1., team=1)
        matches = {
            "a": {"d": diagnose([1], [[[1., 1., 1, 0.]]], {1: [robot]}, self.roster)},
            "b": {"d": diagnose([1, 2], [[], []], {1: [robot], 2: [robot]}, self.roster)},
        }
        pooled = pool(matches, "d")
        self.assertEqual(pooled["recall"]["matched_1.0"], 1/3)
        self.assertEqual(pooled["recall"]["correct_color_0.5"], 0)
        self.assertNotIn("median_dx_m", pooled["counts"])
        matches["b"]["d"]["groups"]["all"]["visible"] += 1
        with self.assertRaisesRegex(ValueError, "incomplete"):
            pool(matches, "d")

    def test_color_is_not_used_to_choose_assignment(self):
        refs = {7: [SimpleNamespace(team=t, x_m=x, y_m=3.) for t, x in
                    [(1, 1.), (4, 1.2), (5, 12.)]]}
        report = diagnose([7], [[[1., 3., 1., -2.]]], refs, self.roster)
        self.assertEqual(report["confusion_1m"], {"0->1": 1})
        counts = report["groups"]["all"]
        self.assertEqual(counts["correct_color_1.0"], 0)
        self.assertEqual(counts["contested"], 1)
        self.assertEqual(counts["no_candidate"], 1)
        self.assertNotIn("median_dx_m", report["groups"]["middle"])
        with self.assertRaises(ValueError):
            diagnose([7], [[[1., 3., 2., -2.]]], refs, self.roster)
        with self.assertRaises(ValueError):
            diagnose([7], [], refs, self.roster)
        with self.assertRaisesRegex(ValueError, "proposal"):
            diagnose([7, 8], [[], [[float("nan"), 3., 1., -2.]]], refs, self.roster)

    def test_audit_replay(self):
        try:
            import torch
            import cv2
        except ModuleNotFoundError:
            self.skipTest("requires torch and OpenCV")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def write(path, obj):
                path = root / path
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(obj))
                return path

            key = "2026cur_qm8"
            video = dict(fingerprint="clip", fps=60)
            cfg = dict(key=key, roster=self.roster, video="clip", fps=60, index=[[5]], sha256="abc")
            write(f"vday/{key}/10.cfg", cfg)
            write("test1/result.json", dict(sha256="abc"))
            reg = write("test1/homography.json", {})
            write(f"matches/{key}.json", dict(match_key=key, video=video, alliances=self.roster))
            write("local/cur/truth/ref.json", dict(match_key=key, video=video, team=1, alliance="blue",
                  keyframes=[dict(frame=5, state="visible", field_xy=[1., 2.])]))
            checkpoint = write("best.pt", {})
            write("manifest.json", dict(training=["a"], validation=[], sources={"a": dict(key="other")}))
            replay = dict(config=cfg, checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                          registration_sha256=hashlib.sha256(reg.read_bytes()).hexdigest(),
                          predictions={"test": [[[1., 2., 0, -1.]]]},
                          counts={"test": {"visible": 1, "proposals": 1, "0.5": 1, "1.0": 1}})
            path = write("replay.json", replay)
            output = root / "report.json"
            result = audit(root, checkpoint, [path], output, ["test"])
            self.assertEqual(result["matches"][key]["test"]["confusion_1m"], {"0->0": 1})
            self.assertEqual(result["pooled"]["test"]["recall"]["correct_color_1.0"], 1)
            self.assertEqual(result["replay_sha256"][key], hashlib.sha256(path.read_bytes()).hexdigest())
            with self.assertRaisesRegex(ValueError, "two decoders"):
                audit(root, checkpoint, [path], root / "bad", ["test"], paired=True)
            replay["predictions"]["other"] = [[[1.6, 2., 0, -1.]]]
            replay["counts"]["other"] = dict(replay["counts"]["test"], **{"0.5": 0})
            write("replay.json", replay)
            for first, second, gained, lost in (("test", "other", 0, 1), ("other", "test", 1, 0)):
                comparison = audit(root, checkpoint, [path], root / first, [first, second], paired=True)
                self.assertEqual(comparison["paired_0.5"]["pooled"],
                                 dict(gained=gained, lost=lost, both=0, neither=0))
            with self.assertRaises(FileExistsError):
                audit(root, checkpoint, [path], output, ["test"])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                audit(root, checkpoint, [path, path], root / "bad", ["test"])
            extra = write("other.pt", {"other": True})
            with self.assertRaisesRegex(ValueError, "stale"):
                audit(root, checkpoint, [path], root / "bad", ["test"], [extra])
            write("replay.json", dict(replay, mirror=None))
            with self.assertRaisesRegex(ValueError, "mirror"):
                audit(root, checkpoint, [path], root / "bad", ["test"])
            write("replay.json", dict(replay, raw_crop=1))
            with self.assertRaisesRegex(ValueError, "crop"):
                audit(root, checkpoint, [path], root / "bad", ["test"])
            write("replay.json", dict(replay, phases="false"))
            with self.assertRaisesRegex(ValueError, "phases"):
                audit(root, checkpoint, [path], root / "bad", ["test"])
            replay["counts"]["test"]["0.25"] = 0
            write("replay.json", replay)
            with self.assertRaisesRegex(ValueError, "counts changed"):
                audit(root, checkpoint, [path], root / "bad", ["test"])
            replay["counts"]["test"]["0.25"] = 1
            replay["counts"]["test"]["visible"] = 0
            write("replay.json", replay)
            with self.assertRaisesRegex(ValueError, "counts changed"):
                audit(root, checkpoint, [path], root / "bad", ["test"])
            checkpoint.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "stale"):
                audit(root, checkpoint, [path], root / "bad", ["test"])
            self.assertFalse((root / "bad").exists())
