import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from synoptic import adapters
from synoptic.__main__ import fingerprint
from synoptic.contract import clock_time, point, validate
from synoptic.evaluate import compare


ROOT = Path(__file__).resolve().parents[1]
MATCH = ROOT / "matches/2026cur_qm8.json"


class PhaseOne(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.video = self.folder / "source.mp4"
        self.video.write_bytes(b"fixture")
        self.match = json.loads(MATCH.read_bytes())
        self.match["aligned_encodes"][0]["fingerprint"] = fingerprint(self.video)
        self.truth = dict(match_key="2026cur_qm8", team=3128, alliance="blue",
                          video=dict(self.match["video"]),
                          keyframes=[dict(frame=f, state="visible", field_xy=[1, 2])
                                     for f in (378, 384, 390, 396, 402)])
        self.path = dict(frame=[378, 384], t=[5, 6], x=[1, 1.75], y=[2, 2],
                         cams=[3, 0], tracker_prob=[.75, None], det_conf=[.8, None])
        self.robot = dict(team_number=3128, alliance="blue", path=self.path)
        self.record = dict(match_key="2026cur_qm8", alliances=self.match["alliances"],
                           timeline=dict(video=dict(self.match["video"])), robots=[self.robot],
                           unidentified=[dict(track_id="B1", alliance="blue", frame=[390],
                                              x=[1], y=[2], t=[1])])
        self.export = dict(schema="frc-vision-scorer.scouting-match", schema_version=3,
                           event_key="2026cur", year=2026, camera_legend=["main", "corner_left"],
                           path_frame=dict(units="m", perspective="absolute",
                                           field_m=self.match["field_m"]), match=self.record)
        self.csv = self.folder / "tracks.csv"
        self.csv.write_text(
            "frame,video_t_s,match_time_s,track_id,team,alliance,x_m,y_m,identity_confidence,is_coasting\n"
            "378,6.3,1,3,3128,blue,1,2,0.9,False\n"
            "384,6.4,2,3,3128,blue,1.75,2,0.8,True\n"
            "390,6.5,3,3,,blue,1,2,0,False\n"
            "396,6.6,4,3,6773,blue,1,2,0.5,False\n"
            "402,6.7,5,3,,blue,,,0,True\n")
        self.output = self.folder / "result.json"

    def run_cli(self, error=None):
        def save(name, data):
            path = self.folder / name
            path.write_text(json.dumps(data))
            return path

        proc = subprocess.run(
            [sys.executable, "-m", "synoptic", save("match.json", self.match),
             "--crabbots", self.csv, "--crabbots-video", self.video,
             "--parallax", save("export.json", self.export), "--truth", save("truth.json", self.truth),
             "--output", self.output], cwd=ROOT, capture_output=True, text=True)
        if error:
            self.assertEqual(proc.returncode, 2, proc.stderr)
            self.assertIn(error, proc.stderr)
            return
        self.assertEqual(proc.returncode, 0, proc.stderr)
        result = json.loads(self.output.read_bytes())
        self.assertEqual(result["scores"], json.loads(proc.stdout))
        return result

    def test_two_runs_one_clock_and_no_overwrite(self):
        result = self.run_cli()
        crab, par = (result["runs"][name] for name in ("crabbots", "parallax"))
        self.assertEqual(crab[0]["t"], par[0]["t"])
        self.assertNotEqual(crab[0]["source_t"], par[0]["source_t"])
        self.assertEqual(par[0]["cameras"], ["main", "corner_left"])
        self.assertEqual(par[0]["tracker_confidence"], .75)
        self.assertEqual(par[1]["source"], "coasting")
        self.assertIsNone(par[2]["team"])
        self.assertEqual(par[2]["source"], "unknown")
        scores = result["scores"]["crabbots"]
        self.assertEqual(scores["all"]["1m"], dict(samples=5, correct=2, unnamed=1, wrong=1, missed=1))
        self.assertEqual(scores["all"]["0.5m"]["correct"], 1)
        self.assertEqual(scores["observed"]["1m"]["missed"], 2)
        self.assertEqual(result["scores"]["parallax"]["all"]["1m"]["unnamed"], 1)
        self.run_cli("File exists")
        self.assertEqual(json.loads(self.output.read_bytes()), result)

    def test_showcase_has_no_observed_only_scores(self):
        self.export = dict(schema="parallax.showcase.match", version=1, event_key="2026cur",
                           match_key="2026cur_qm8", alliances=self.match["alliances"],
                           source=dict(fps=60, youtube_key="Pialfz0joK8"),
                           robots=[dict(team_number=3128, alliance="blue", frame=[378], x=[1], y=[2])])
        scores = self.run_cli()["scores"]["parallax"]
        self.assertIsNone(scores["observed"])
        self.assertEqual(scores["all"]["1m"]["correct"], 1)

    def test_video_and_roster_checks(self):
        self.truth["video"]["fingerprint"] = "wrong"
        self.run_cli("truth fingerprint mismatch")
        self.record["timeline"]["video"]["fps"] = 30
        self.run_cli("fps mismatch")
        self.record["timeline"]["video"]["fps"] = 60
        self.robot["team_number"] = 6497
        self.run_cli("not on blue roster")
        self.video.write_bytes(b"unrelated")
        self.run_cli("video fingerprint mismatch")
        self.assertFalse(self.output.exists())

    def test_incomplete_or_inconsistent_evidence(self):
        self.truth["keyframes"] = []
        self.run_cli("no visible")
        self.path["cams"] = [0, 4]
        self.run_cli("undefined camera mask")
        self.path["cams"] = [0]
        self.run_cli("zip()")
        (self.folder / "run_meta.json").write_text('{"match_key":"other"}')
        self.run_cli("run metadata mismatch")
        self.assertFalse(self.output.exists())

    def test_event_selection_and_no_camera_data(self):
        self.export["schema"] = "frc-vision-scorer.scouting-export"
        self.export["matches"] = [dict(match_key="unused"), self.export.pop("match")]
        del self.path["cams"]
        self.assertEqual(next(adapters.parallax(self.match, self.export)).source, "unknown")
        self.export["matches"].append(self.record)
        with self.assertRaisesRegex(ValueError, "duplicate match"):
            list(adapters.parallax(self.match, self.export))

    def test_missing_camera_legend_does_not_imply_observations(self):
        del self.export["camera_legend"]
        result = self.run_cli()
        self.assertIsNone(result["scores"]["parallax"]["observed"])
        self.assertEqual(result["runs"]["parallax"][0]["cameras"], [])
        self.output.unlink()
        self.truth["team"] = None
        self.run_cli("missing truth team")

    def test_play_intervals_and_invalid_geometry(self):
        for frame in (372, 1575, 1814, 10215):
            self.assertIsNone(clock_time(self.match, frame))
        self.assertEqual(clock_time(self.match, 373), 0)
        self.assertEqual(clock_time(self.match, 1815), 20)
        self.match["field_m"][0] = -1
        with self.assertRaisesRegex(ValueError, "field dimensions"):
            validate(self.match)

    def test_global_matching_does_not_reuse_predictions_or_prefer_team(self):
        def at(team, x):
            return point(self.match, 378, str(team), team, "blue", x, 0, "observed")
        truth = [at(3128, 1), at(6773, 1.8)]
        results = compare(truth, {"single": [at(3128, 1.7)], "two": [at(3128, 1.3), at(6773, .4)]})
        self.assertEqual(results["single"]["all"]["1m"]["missed"], 1)
        self.assertEqual(results["single"]["all"]["1m"]["wrong"], 1)
        self.assertEqual(results["two"]["all"]["1m"]["wrong"], 2)

    def test_optional_parquet(self):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("optional pyarrow not installed")
        path = self.folder / "tracks.parquet"
        rows = [dict(frame=378 + i * 6, video_t_s=6.3 + i / 10, match_time_s=i,
                     track_id=1, team=float("nan"), alliance="blue", x_m=1., y_m=2.,
                     identity_confidence=None, pos_source=i, box_conf=float("nan")) for i in range(3)]
        pq.write_table(pa.Table.from_pylist(rows), path)
        points = list(adapters.crabbots(self.match, path))
        self.assertEqual([p.source for p in points], ["observed", "interpolated", "held"])
        self.assertTrue(all(p.team is None and p.detector_confidence is None for p in points))
