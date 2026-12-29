import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from synoptic.contract import point
from synoptic.__main__ import fingerprint

ROOT = Path(__file__).resolve().parents[1]


class Benchmark(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def save(self, name, obj):
        path = self.folder / name
        path.write_text(json.dumps(obj))
        return path

    def case(self, key, teams, secondary=(), source="observed"):
        match = json.loads((ROOT / "matches/2026cur_qm8.json").read_bytes())
        match["match_key"] = key
        match["video"]["fingerprint"] = key
        frames = [378 + i * 6 for i in range(len(teams))]
        truth = dict(match_key=key, video=match["video"], team=3128, alliance="blue",
                     keyframes=[dict(frame=f, state="visible", field_xy=[1, 2]) for f in frames])

        def run(labels, provenance):
            return [asdict(point(match, f, "robot", team, "blue", 1, 2, provenance))
                    for f, team in zip(frames, labels) if team != "gap"]

        comparison = dict(schema_version=1, match=match, crabbots_video=key, scores={},
                          runs=dict(crabbots=run(teams, "observed"),
                                    parallax=run(secondary, source)))
        return ["--case", self.save(key + ".json", comparison), self.save(key + ".gt", truth)]

    def cli(self, *args, status=0, error=None):
        proc = subprocess.run([sys.executable, "-m", "synoptic.benchmark", *args],
                              cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(proc.returncode, status, proc.stderr)
        if error:
            self.assertIn(error, proc.stderr)
            return
        return json.loads(proc.stdout)

    def test_overnight_resume_stop_and_changed_evidence(self):
        case = self.case("development", [3128, "gap", 3128], [3128]*3)
        cases = [[f.name for f in case[1:]]]
        config = self.save("overnight.json", dict(iterations=12, cases=cases))
        cmd = [sys.executable, "-m", "synoptic.overnight", config]
        stop = self.folder / "STOP"
        checkpoint = self.folder / "overnight.state.json"
        stop.touch()
        subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
        self.assertEqual(json.loads(checkpoint.read_bytes())["rows"], [])
        stop.unlink()
        subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
        first = json.loads(checkpoint.read_bytes())["rows"]
        self.assertEqual(len(first), 12)
        self.save("overnight.json", dict(iterations=24, cases=cases))
        subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
        original = checkpoint.read_bytes()
        rows = json.loads(original)["rows"]
        self.assertEqual(rows[:12], first)
        self.assertEqual(len({json.dumps(r["policy"], sort_keys=True) for r in rows}), 24)
        self.assertEqual(rows[0]["results"][0]["measured"]["correct"], 3)
        journal = self.folder / "benchmark.md"
        journal.unlink()
        subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
        self.assertIn("|24|", journal.read_text(encoding="utf-8"))
        self.assertLessEqual(sum(line.startswith("|") for line in
                                 journal.read_text(encoding="utf-8").splitlines()), 6)
        case[2].write_text("{}")
        self.assertEqual(subprocess.run(cmd, cwd=ROOT, capture_output=True).returncode, 2)
        self.assertEqual(checkpoint.read_bytes(), original)

    def test_fallback_campaign_is_bounded_and_cannot_mix_with_adaptive(self):
        case = self.case("main", [3128, "gap"], [3128]*2)
        cfg = dict(iterations=24, cases=[[f.name for f in case[1:]]], campaign="fallback")
        config = self.save("overnight.json", cfg)
        cmd = [sys.executable, "-m", "synoptic.overnight", config]
        subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
        checkpoint = self.folder / "overnight.state.json"
        original = checkpoint.read_bytes()
        rows = json.loads(original)["rows"]
        self.assertEqual(len({json.dumps(r["policy"], sort_keys=True) for r in rows}), 24)
        for change, message in [({"iterations": 25}, b"up to 24"), ({"campaign": None}, b"campaign or code changed")]:
            self.save("overnight.json", {**cfg, **change})
            result = subprocess.run(cmd, cwd=ROOT, capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn(message, result.stderr)
            self.assertEqual(checkpoint.read_bytes(), original)

    def test_overnight_unknown_after_cap(self):
        case = self.case("uncertain", [3128], ["gap"])
        data = json.loads(case[1].read_bytes())
        data["runs"]["crabbots"][0]["source"] = "unknown"
        case[1].write_text(json.dumps(data))
        config = self.save("overnight.json", dict(iterations=9, cases=[[f.name for f in case[1:]]]))
        subprocess.run([sys.executable, "-m", "synoptic.overnight", config],
                       cwd=ROOT, check=True, capture_output=True)
        state = json.loads((self.folder / "overnight.state.json").read_bytes())
        self.assertTrue(all(r["results"][0]["measured"] is None for r in state["rows"]))
        self.assertIn("No iteration beats", (self.folder / "benchmark.md").read_text(encoding="utf-8"))

    def test_occlusion_sweep_cli_and_rejection(self):
        case = self.case("2026cur_qm8", [3128, "gap", 3128], [3128]*3)
        output = self.folder / "sweep.json"
        cmd = [sys.executable, "-m", "synoptic.occlusion", *case, "--output", output]
        subprocess.run(cmd, cwd=ROOT, check=True)
        report, = json.loads(output.read_bytes())
        runs = report["results"]
        self.assertEqual(runs["primary"]["all"]["correct"], 2)
        self.assertEqual(runs["recover_0"]["measured"]["correct"], 3)
        self.assertEqual(runs["guard_corner_1"]["all"]["correct"], 2)
        self.assertEqual(runs["smooth_12"]["changes"]["recovered"], 1)
        case[1].write_text("{}")
        output.unlink()
        self.assertNotEqual(subprocess.run(cmd, cwd=ROOT, capture_output=True).returncode, 0)
        self.assertFalse(output.exists())

    def test_occlusion_unknown_provenance_and_repeat(self):
        case = self.case("unknown", [3128], [3128], "unknown")
        data = json.loads(case[1].read_bytes())
        data["runs"]["crabbots"][0]["source"] = "unknown"
        case[1].write_text(json.dumps(data))
        output = self.folder / "sweep.json"
        cmd = [sys.executable, "-m", "synoptic.occlusion", *case, "--output", output]
        subprocess.run(cmd, cwd=ROOT, check=True)
        original = output.read_bytes()
        runs = json.loads(original)[0]["results"]
        self.assertEqual(runs["primary"]["all"]["correct"], 1)
        self.assertIsNone(runs["primary"]["measured"])
        self.assertIsNone(runs["recover_0"]["measured"])
        self.assertEqual(subprocess.run(cmd, cwd=ROOT, capture_output=True).returncode, 2)
        self.assertEqual(output.read_bytes(), original)

    def test_real_comparison_cli_with_separate_team_annotations(self):
        video = self.folder / "source.mp4"
        video.write_bytes(b"source")
        match = json.loads((ROOT / "matches/2026cur_qm8.json").read_bytes())
        match["video"]["fingerprint"] = fingerprint(video)
        export = dict(schema="parallax.showcase.match", version=1, event_key=match["event_key"],
                      match_key=match["match_key"], alliances=match["alliances"],
                      source=match["video"], robots=[dict(team_number=6773, alliance="blue",
                                                         frame=[378], x=[5], y=[2])])
        tracks = self.folder / "tracks.csv"
        tracks.write_text("frame,video_t_s,match_time_s,track_id,team,alliance,x_m,y_m,"
                          "identity_confidence,is_coasting\n378,6.3,1,1,3128,blue,1,2,1,False\n")
        labels = [self.save(f"{team}.json", dict(match_key=match["match_key"], video=match["video"],
                   team=team, alliance="blue", keyframes=[dict(frame=378, state="visible",
                                                              field_xy=[x, 2])]))
                  for team, x in [(3128, 1), (6773, 5)]]
        output = self.folder / "comparison.json"
        subprocess.run([sys.executable, "-m", "synoptic", self.save("match.json", match),
                        "--crabbots", tracks, "--crabbots-video", video,
                        "--parallax", self.save("parallax.json", export), "--truth", labels[0],
                        "--output", output], cwd=ROOT, capture_output=True, check=True)
        report = self.cli("--case", output, *labels, "--check")
        self.assertEqual(report["matches"][0]["truth_team_coverage"], 2 / 6)
        self.assertEqual(report["matches"][0]["shared_frames"], 1)
        self.assertEqual(report["matches"][0]["substitutions"], 0)
        self.assertEqual(report["aggregate"]["hybrid_shared_frames"]["all"]["correct_1m"], 1)
        scores = report["aggregate"]
        for name in ("crabbots", "parallax"):
            self.assertEqual(scores[name]["all"]["coverage"], .5)
        self.assertEqual(scores["hybrid"]["all"]["named_coverage"], 1)
        self.assertEqual(scores["hybrid"]["observed"]["coverage"], .5)

    def test_multiple_cases_recompute_and_pool_by_sample(self):
        first = self.case("one", [None, "gap", "gap"], [3128, 3128])
        second = self.case("two", [3128], [3128], "unknown")
        output = self.folder / "report.json"
        report = self.cli(*first, *second, "--output", output, "--check", status=1)
        self.assertEqual(json.loads(output.read_bytes()), report)
        self.assertEqual(report["matches"][0]["unlabeled_teams"], [2637, 2724, 6497, 6773, 9066])
        scores = report["aggregate"]
        self.assertEqual(scores["crabbots"]["all"]["1m"]["unnamed"], 1)
        self.assertEqual(scores["crabbots"]["all"]["coverage"], .5)
        self.assertEqual(scores["crabbots"]["all"]["named_coverage"], .25)
        self.assertIsNone(scores["parallax"]["observed"])
        self.assertEqual(scores["hybrid"]["observed"]["correct_1m"], .75)
        self.assertEqual(scores["hybrid"]["all"]["coverage"], .75)
        self.cli(*first, *second, "--min-coverage", ".75", "--min-correct-1m", ".75",
                 "--min-correct-05m", ".75", "--check")
        self.cli(*first, "--output", output, status=2, error="File exists")

    def test_swaps_break_at_gaps_label_changes_and_match_boundaries(self):
        first = self.case("one", [6773, 6773, 9066, "gap", 9066, 9066])
        second = self.case("two", [9066, 3128])
        report = self.cli(*first, *second, "--wrong-below", ".75", "--max-swap-s", ".2")
        result = report["aggregate"]["hybrid"]["all"]
        self.assertEqual(result["swap_count"], 4)
        episodes = report["matches"][0]["scores"]["hybrid"]["all"]["swaps"]
        self.assertEqual(episodes[0], dict(team=3128, assigned_team=6773, samples=2,
                                          start_s=0, end_s_exclusive=.2, duration_s=.2))
        self.assertEqual(result["longest_swap_s"], .2)
        self.assertTrue(result["checks"]["longest_swap_s"])
        self.assertFalse(result["checks"]["wrong_rate"])
        self.assertEqual(result["wrong_rate"], .75)

    def test_missing_source_fingerprint_cannot_bypass_video_check(self):
        case = self.case("one", [3128])
        data = json.loads(case[1].read_bytes())
        output = self.folder / "report.json"
        for fingerprint_value in (None, "wrong"):
            data["crabbots_video"] = fingerprint_value
            self.save(case[1].name, data)
            self.cli(*case, "--output", output, status=2, error="fingerprint")
            self.assertFalse(output.exists())
        data["crabbots_video"] = data["match"]["aligned_encodes"][0]["fingerprint"]
        self.save(case[1].name, data)
        report = self.cli(*case, "--output", output)
        self.assertEqual(self.cli(*case), report)

    def test_invalid_cases(self):
        case = self.case("one", [3128])
        other = self.case("two", [3128])
        self.cli(*case, *case, status=2, error="duplicate match")
        self.cli(*case[:2], other[2], status=2, error="wrong truth match")
        self.cli(*case[:2], status=2, error="truth file")
        self.cli(*case, "--min-coverage", "nan", status=2, error="rates")
        data = json.loads(case[1].read_bytes())
        data["runs"]["crabbots"][0]["t"] += 1
        self.save(case[1].name, data)
        self.cli(*case, status=2, error="point clock mismatch")
