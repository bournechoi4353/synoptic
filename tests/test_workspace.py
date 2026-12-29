import json
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path


class WorkspaceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root / "event"
        self.feed = self.root / "matches.json"
        self.video = self.root / "videos"
        self.video.mkdir()
        self.rows = [
            dict(event_key="2026cur", key=f"2026cur_qm{i}", time=i,
                 alliances={"red": dict(team_keys=["frc1", "frc2", "frc3"], score=-1),
                            "blue": dict(team_keys=["frc4", "frc5", "frc6"], score=0)},
                 videos=[dict(type="youtube", key="<test>")])
            for i in (10, 1, 2)]
        self.feed.write_text(json.dumps(self.rows))
        self.setup_args = ["--schedule", self.feed, "--recordings", self.video]

    def cli(self, *args, status=0):
        result = subprocess.run([sys.executable, "-m", "synoptic.workspace", self.db, *args],
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, status, result.stderr)
        if status != 2:
            return json.loads((self.db / "event.json").read_text())

    def test_cache_and_rejected_refresh(self):
        self.cli(status=2)
        first = self.cli(*self.setup_args)
        self.assertEqual(first["teams"]["1"], ["2026cur_qm1", "2026cur_qm2", "2026cur_qm10"])
        self.assertEqual(first["matches"][0]["scores"], {"blue": 0, "red": None})
        self.assertEqual(first["jobs"], [])
        self.feed.write_text(json.dumps([self.rows[0]] * 2))
        failed = self.cli("--scan", status=1)
        self.assertEqual(first["matches"], failed["matches"])
        self.feed.unlink()
        self.video.rmdir()
        (self.db / "index.html").unlink()
        self.assertEqual(self.cli(), failed)
        html = (self.db / "index.html").read_text()
        self.assertIn("Team 1", html)
        self.assertIn("&lt;test&gt;", html)
        self.assertTrue(self.cli("--scan", status=1)["warning"])

    def test_rejected_source_does_not_redirect_future_scans(self):
        first = self.cli(*self.setup_args)
        other = self.root / "wrong.json"
        other.write_text(json.dumps(self.rows).replace("2026cur", "2026other"))
        rejected = self.cli("--schedule", other, status=1)
        self.assertEqual(rejected["matches"], first["matches"])
        self.rows[0]["alliances"]["blue"]["score"] = 85
        self.feed.write_text(json.dumps(self.rows))
        for _ in range(2):
            self.assertEqual(self.cli("--scan")["matches"][-1]["scores"]["blue"], 85)

    def test_manifest(self):
        result = self.cli("--schedule", "matches/2026cur_qm8.json")
        self.assertEqual(result["teams"]["9066"], ["2026cur_qm8"])
        self.assertEqual(result["matches"][0]["videos"][0]["key"], "Pialfz0joK8")

    def test_watch_refreshes_after_outage(self):
        self.cli(*self.setup_args)
        self.feed.unlink()
        with subprocess.Popen([sys.executable, "-m", "synoptic.workspace", self.db,
                               "--watch", "1"], stderr=subprocess.DEVNULL) as proc:
            try:
                recovered = False
                for _ in range(60):
                    state = json.loads((self.db / "event.json").read_text())
                    if state["warning"] and not recovered:
                        self.feed.write_text(json.dumps(self.rows[:1]))
                        recovered = True
                    if recovered and not state["warning"] and len(state["matches"]) == 1:
                        return
                    time.sleep(.1)
                self.fail("watcher did not recover")
            finally:
                proc.terminate()

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs FFmpeg")
    def test_late_recordings_and_recovery(self):
        def record(path, color):
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                            f"color={color}:size=32x32:duration=1", "-c:v", "mpeg4", str(path)],
                           check=True)

        broken = self.video / "2026cur_qm1.mp4"
        broken.write_bytes(b"broken")
        main = self.video / "2026cur_qm10-main.mp4"
        record(main, "blue")
        shutil.copy(main, self.video / "2026cur_qm10-copy.mp4")
        first = self.cli(*self.setup_args)
        self.assertEqual([m["footage"] for m in first["matches"]],
                         ["invalid", "unavailable", "queued"])
        self.assertEqual(len(first["jobs"]), 1)
        record(broken, "red")
        late = self.video / "2026cur_qm2.mp4"
        shutil.copy(main, late)
        self.rows[0]["videos"] = []
        self.feed.write_text(json.dumps(self.rows))
        conflict = self.cli("--scan")
        self.assertEqual(conflict["matches"][-1]["videos"], [])
        self.assertEqual([m["footage"] for m in conflict["matches"]],
                         ["queued", "ambiguous", "ambiguous"])
        self.assertEqual(sum(j["status"] == "queued" for j in conflict["jobs"]), 1)
        record(late, "green")
        self.feed.unlink()
        jobs = self.cli("--scan", status=1)["jobs"]
        self.assertEqual(len(jobs), 3)
        self.assertTrue(all(j["status"] == "queued" for j in jobs))
        self.assertEqual(self.cli("--scan", status=1)["jobs"], jobs)
