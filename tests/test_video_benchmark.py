import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from synoptic import video_benchmark as video
from synoptic.__main__ import fingerprint


class VideoBenchmark(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.config = root / "config.json"
        self.output = root / "scores.json"
        self.movie = root / "input"
        self.movie.write_bytes(b"video")
        self.match = json.loads((Path(__file__).resolve().parents[1] /
                                 "matches/2026cur_qm8.json").read_bytes())
        self.match["video"]["fingerprint"] = fingerprint(self.movie)
        key = self.match["match_key"]
        self.result = root / "result.json"
        self.result.write_text(json.dumps(dict(match_key=key, sha256=video.sha256(self.movie))))
        self.label = root / "label.json"
        f = next(video.clips(self.match))[0]
        self.label.write_text(json.dumps(dict(match_key=key, video=self.match["video"],
            team=3128, alliance="blue", keyframes=[
                dict(frame=f+2, state="visible", field_xy=[1, 2]),
                dict(frame=f+6, state="hidden")])))
        self.config.write_text(json.dumps(dict(match=self.match, video=str(self.movie),
            crab=str(root), para=str(root), labels=[str(self.label)])))

    @patch.object(video, "Reader")
    @patch.object(video, "frames")
    def test_all_versions_and_no_overwrite(self, frames, reader):
        frames.side_effect = lambda v, c, p, indices: ((f, None, []) for f in indices)
        video.run(self.config, self.output)
        original = self.output.read_bytes()
        report = json.loads(original)
        self.assertEqual(len(report["frames"]), 180)
        self.assertEqual(reader.return_value.enrich.call_count, 180)
        self.assertEqual(list(report["results"]), [f"V{i}" for i in range(1, 21)])
        for result in report["results"].values():
            for mode in ("all", "close", "observed"):
                self.assertEqual(result[mode]["missed"], 1)
        with self.assertRaisesRegex(ValueError, "already exists"):
            video.run(self.config, self.output)
        self.assertEqual(self.output.read_bytes(), original)
        frames.assert_called_once()

    def test_cli_rejects_vacant_station_before_inference(self):
        cfg = json.loads(self.config.read_bytes())
        cfg["match"]["alliances"]["red"][0] = None
        self.config.write_text(json.dumps(cfg))
        with self.assertRaisesRegex(ValueError, "six roster teams"):
            video.run(self.config, self.output)
        proc = subprocess.run([sys.executable, "-m", "synoptic.video_benchmark",
                               self.config, self.output], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parents[1])
        self.assertEqual(proc.returncode, 2)
        self.assertIn("six roster teams", proc.stderr)
        self.assertFalse(self.output.exists())

    def test_reject_mismatched_inputs(self):
        with self.assertRaisesRegex(ValueError, "source frames"):
            video.benchmark(self.match, {}, [self.label])
        with self.assertRaisesRegex(ValueError, "reference team"):
            video.reference(self.match, [self.label, self.label], next(video.clips(self.match)))
        self.result.write_text('{"sha256":"stale"}')
        with self.assertRaisesRegex(ValueError, "calibration source"):
            video.run(self.config, self.output)
        self.movie.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "wrong input video"):
            video.run(self.config, self.output)
        self.assertFalse(self.output.exists())
