import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from synoptic import launches, models, workspace


class LaunchTest(unittest.TestCase):
    def test_workspace_parallax_to_offline_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key = "2026cur_qm8"
            (root / "config.yaml").write_text("test")
            (root / f"{key}.mp4").write_bytes(b"recording")
            digest = models.sha256(root / f"{key}.mp4")
            result = dict(status="completed", revision=models.PARALLAX_REV, models=models.PARALLAX,
                          calibrated_views=["main"], match_key=key, job="job", sha256=digest)
            (root / "result.json").write_text(json.dumps(result))
            robots = [(6497, 1, "passing"), (2724, 4, "shooting")]
            signals = [dict(robot=str(t), alliance="red", x=x, y=2, action=kind,
                            has_box=True, shoot_score=1.2, pass_score=1.3) for t, x, kind in robots]
            fuel = dict(version=1, meta=dict(match_key=key, event_key="2026cur", replay_id="job"),
                        field_m=[16, 8], frames=[dict(frame_num=10, launches=signals)])
            path = root / "floor_fuel.json.gz"
            path.write_bytes(gzip.compress(json.dumps(fuel).encode()))

            def normalize(request, out):
                points = [dict(t=1, frame=10, track=str(t), source="observed", team=t,
                               alliance="red", identity_confidence=.9, x_m=x, y_m=2)
                          for t, x, _ in robots]
                (out / "observations.json").write_text(json.dumps(points))
                return dict(observations=2, field_m=[16, 8], fps=10, clock=dict(auto_s=20, teleop_s=140))

            def run(*args):
                with patch("sys.argv", ["workspace", str(root), *map(str, args)]):
                    self.assertEqual(workspace.main(), 0)
                return json.loads((root / "recommendations.json").read_bytes())

            with patch("synoptic.worker.normalize", normalize), patch("synoptic.worker.subprocess"), \
                    patch("synoptic.intake.inspect_video", return_value=dict(sha256=digest, fps=10)):
                options = run("--schedule", "matches/2026cur_qm8.json", "--recordings", root,
                              "--worker", root, root, "--parallax-run", root)
            pair, = options["recommendations"]
            self.assertEqual((pair["passer"], pair["shooter"]), (6497, 2724))
            self.assertIsNone(options["briefings"][0]["recommendations"])
            self.assertIn("unconfirmed launch", (root/"recommendations.html").read_text())
            self.assertIn("recommendations.html", (root/"index.html").read_text())
            match, = json.loads((root/"actions.json").read_bytes())["matches"]
            self.assertIsNone(match["teams"]["2724"]["metrics"]["shots"])
            self.assertIsNone(match["teams"]["6497"]["metrics"]["passes"])
            paths = json.loads((root/match["replay"]).with_name("paths.json").read_bytes())
            signals[0]["has_box"] = False
            signals[1]["robot"] = "6497"
            self.assertFalse(launches.candidates(paths, fuel, digest))
            fuel["meta"]["replay_id"] = "different"
            path.write_bytes(gzip.compress(json.dumps(fuel).encode()))
            with patch("sys.stderr"):
                self.assertEqual(run("--parallax-run", root), options)
                path.write_bytes(path.read_bytes()[:10])
                self.assertEqual(run("--parallax-run", root), options)
            path.unlink()
            self.assertEqual(run(), options)
            (root/match["launch_evidence"][0]).write_text("{")
            self.assertIsNone(run()["recommendations"])
