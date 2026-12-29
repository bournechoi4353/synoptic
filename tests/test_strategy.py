import json
from pathlib import Path
import tempfile
import unittest
import shutil
import subprocess
from unittest.mock import patch

from synoptic import evidence, strategy, workspace


class StrategyTest(unittest.TestCase):
    def test_crossing_requires_connected_measured_positions(self):
        path = {t: dict(x_m=x, y_m=3, evidence=[dict(frame=t*6)])
                for t, x in enumerate([7, 7.8, 8, 8.8, 8.3, 8.7])}
        events = evidence.crossings(path, 0, 6, 8)
        self.assertEqual(events, [dict(tick=3, start_tick=0, start_sources=[dict(frame=0)],
                                       direction="increasing_x",
                                       sources=[dict(frame=18)])])
        self.assertFalse(evidence.crossings(path, 1, 6, 8))
        del path[2]
        self.assertFalse(evidence.crossings(path, 0, 6, 8))
        path[2] = dict(x_m=8, y_m=5)
        self.assertFalse(evidence.crossings(path, 0, 6, 8))

    def test_adjacent_only(self):
        p = dict(x_m=0, y_m=0)
        points = {0: p, 2: p, 3: dict(p, x_m=2)}
        self.assertIsNone(strategy.movement(points, 0, 4)["measured_m"])
        points[1] = p
        self.assertEqual(strategy.movement(points, 0, 4)["measured_m"], 0)
        self.assertEqual(strategy.movement(points, 1, 2)["samples"], 1)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs FFmpeg")
    def test_workspace_rejects_truncated_clip_without_opening_offline_feed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.yaml").write_text("test")
            video = root / "2026cur_qm8.mp4"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                            "color=blue:size=32x32:rate=10:duration=10", str(video)], check=True)

            def normalize(request, out):
                points = [dict(t=t/10, frame=30+t, track="1", source="observed", team=6497,
                               alliance="red", identity_confidence=.9, x_m=x, y_m=2)
                          for t, x in enumerate([7.2, 8, 8.8])]
                (out / "observations.json").write_text(json.dumps(points))
                return dict(observations=3, field_m=[16, 8], fps=10, clock=dict(auto_s=20, teleop_s=140))

            def run(*flags):
                with patch("sys.argv", ["workspace", str(root), *flags]):
                    self.assertEqual(workspace.main(), 0)
                brief = json.loads((root / "strategy.json").read_text())["briefings"][0]
                return brief["measured"]["6497"]["auto"]["crossings"][0].get("clip")

            with patch("synoptic.worker.normalize", normalize), patch("synoptic.worker.subprocess"):
                link = run("--schedule", "matches/2026cur_qm8.json", "--recordings", str(root),
                           "--worker", str(root), str(root))
            clip = root / link
            clip.write_bytes(clip.read_bytes()[:32])
            with patch("synoptic.evidence.encode") as encode:
                self.assertIsNone(run())
                self.assertIsNone(run())
                encode.assert_not_called()
            self.assertEqual(run("--scan"), link)
            self.assertGreater(clip.stat().st_size, 32)
            video.unlink()
            self.assertEqual(run("--scan"), link)
            self.assertEqual(run(), link)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs FFmpeg")
    def test_slow_crossing_clip_and_offline_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "test.mp4"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                            "color=blue:size=32x32:rate=10:duration=10", str(video)], check=True)
            digest = evidence.sha256(video)
            points = {t: dict(x_m=7.25+t*1.5/40, y_m=1, evidence=[dict(view=digest, frame=t+30)])
                      for t in range(41)}
            event, = evidence.crossings(points, 0, 41, 8)
            state = dict(inputs=[dict(path=str(video), status="queued", sha256=digest)],
                         matches=[dict(match_key="m", analyses={digest: dict(fps=10)})])
            report = dict(briefings=[dict(match_key="m", measured={"1":{"auto":{"crossings":[event]}}})])
            with patch("synoptic.evidence.encode", side_effect=subprocess.TimeoutExpired("ffmpeg", 30)):
                evidence.clips(root, state, report)
                self.assertNotIn("clip", event)
            evidence.clips(root, state, report)
            clip = event.pop("clip")
            duration = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
                "stream=duration", "-of", "csv=p=0", str(root / clip)])
            self.assertAlmostEqual(float(duration), 8)
            state["inputs"] = []
            with patch("synoptic.evidence.shutil.which", return_value=None):
                evidence.clips(root, state, report)
                self.assertEqual(event.pop("clip"), clip)
            event["start_sources"][0]["view"] = "other"
            evidence.clips(root, state, report)
            self.assertNotIn("clip", event)

    def test_timed_overlap_requires_continuous_evidence(self):
        path = {t: dict(x_m=1, y_m=2) for t in [0, 1, 3, 4, 5]}
        self.assertIsNone(strategy.overlap(path, path))
        path[2] = path[0]
        self.assertEqual(strategy.overlap(path, path), 0)
        self.assertIsNone(strategy.overlap(path, {t: dict(p, y_m=4) for t, p in path.items()}))

    def test_prior_evidence_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = dict(views={"a": dict(clock=dict(auto_s=20, teleop_s=140), field_m=[16, 8])},
                        frames=[dict(tick=t, robots=[dict(team=team, x_m=team, y_m=0)
                                                     for team in (1, 2)])
                                for t in [0, 1, 2, 3, 4, 200, 1300]])
            root = Path(tmp)
            (root / "paths.json").write_text(json.dumps(data))
            first = dict(match_key="2026abc_qm1", report="index.html",
                         alliances=dict(red=[1, 2, 3], blue=[4, 5, 6]), scores=dict(red=95, blue=0))
            second = dict(first, match_key="2026abc_qm2", report=None)
            third = dict(second, match_key="2026abc_qm3", alliances=dict(blue=[1, 2, 3],
                                                                         red=[4, 5, 6]))
            state = dict(matches=[first, second, third], teams={"1": [1, 2, 3]}, event_key="2026abc")
            report = strategy.build(root, state)
            a, b, c = report["briefings"]
            self.assertFalse(a["potential_overlaps"])
            self.assertEqual(b["potential_overlaps"][0]["tick"], 0)
            self.assertFalse(c["potential_overlaps"])
            self.assertIsNone(b["teams"][2]["phases"])
            self.assertIsNone(a["measured"]["3"])
            self.assertEqual(a["measured"]["1"]["endgame"]["samples"], 1)
            self.assertEqual(a["measured"]["1"]["teleop"]["expected"], 1100)
            self.assertIsNone(report["ranking"])
            self.assertIn('href="index.html#1300"', strategy.page(report))
