import json
import runpy
from pathlib import Path
from types import SimpleNamespace
from dataclasses import make_dataclass
from unittest.mock import Mock
import sqlite3
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from synoptic import cascade, models, worker, workspace
from synoptic.backup import snapshot
from synoptic.fusion import _combined_rate, fuse
from synoptic.clock import refine
from synoptic.crabbots import tracking_grid
from synoptic.parallax import calibrate, clock_reads, export_replay, synchronized_windows


class Vision(unittest.TestCase):
    def test_combined_rate_matches_source_stride(self):
        fps = 60000 / 1001  # San Diego QM14
        self.assertTrue(_combined_rate(fps, 10000 / 1001))
        self.assertTrue(_combined_rate(60, 10))
        self.assertFalse(_combined_rate(fps, fps / 5))
        self.assertFalse(_combined_rate(60, 10000 / 1001))

    def test_combined_profile(self):
        check = Path(__file__).resolve().parents[1] / "benchmarks/2026-12-29/Bourne/check.py"
        audit = runpy.run_path(str(check))["check"]
        self.assertEqual(audit(),
                         dict(samples=23654, correct=22859, wrong=62))
        with self.assertRaisesRegex(ValueError, "all three"):
            audit([check])
        self.assertIs(models.main_pins(None), models.CRABBOTS)
        with self.assertRaises(ValueError):
            models.main_pins("unverified")
        argv = ["workspace","event","--worker","code","data","--cascade","px","--combined-20261229"]
        with patch("sys.argv", argv), patch.object(workspace, "run") as run:
            workspace.main()
            args = run.call_args.args[0]
            self.assertTrue(args.fast and args.v2_planning and args.gap_only and args.event_calibration)
            self.assertEqual(args.min_gap_s, 2)
        with patch("sys.argv", argv+["--min-gap-s","0.5"]), patch("sys.stderr"), self.assertRaises(SystemExit):
            workspace.main()

    def test_continuous_tracking_grid_across_clock_pause(self):
        grid = tracking_grid([0, 0, 3, 3, 6, 6], 30, 10, 4980)
        periods = [dict(processing_start_frame=0, start_frame=20),
                   dict(processing_start_frame=695, start_frame=710)]
        compute = Mock(return_value=([(0, 690), (695, 4979)], periods, False, None))
        stride, aligned = synchronized_windows(compute, grid, 10)
        windows, updated, _, _ = aligned([], 30, 4980, auto_only=False)
        self.assertEqual(stride, 3)
        self.assertEqual(windows, [(0, 690), (696, 4979)])
        self.assertEqual(updated[1], dict(processing_start_frame=696, start_frame=710))
        self.assertEqual(periods[1]["processing_start_frame"], 695)
        frames = [i for a, b in windows for i in range(a, b + 1, stride)]
        self.assertTrue(set(frames) <= set(range(0, 4980, 3)))
        self.assertEqual(frames[-1], 4977)

    def test_nonzero_origin_and_dense_primary(self):
        grid = tracking_grid([61, 63, 65], 59.94, 29.97, 600)
        compute = Mock(return_value=([(11, 599)], [], False, None))
        stride, aligned = synchronized_windows(compute, grid, 10)
        self.assertEqual(stride, 6)
        self.assertEqual(aligned([], 59.94, 600)[0], [(13, 599)])
        for fps, n in [(30, 600), (59.94, 601)]:
            with self.assertRaisesRegex(ValueError, "video mismatch"):
                aligned([], fps, n)
        compute.return_value = ([(0, 599)], [], True, "no clock")
        with self.assertRaisesRegex(ValueError, "fallback"):
            aligned([], 59.94, 600)
        with self.assertRaisesRegex(ValueError, "irregular"):
            tracking_grid([1, 3, 7], 60, 30, 600)

    def test_auto_begins_at_first_frame(self):
        rough = SimpleNamespace(auto_start_s=-.25, teleop_start_s=23,
                                auto_s=20, teleop_s=140)
        def samples(offset):
            return [(start + i / 10, duration - i // 10)
                    for start, duration in [(offset, 20), (23, 140)]
                    for i in range(101) if start + i / 10 >= 0]
        fit = refine(samples(0), rough)
        self.assertEqual(fit["auto"]["start_s"], 0)
        self.assertAlmostEqual(fit["auto"]["unclipped_start_s"], -.05)
        with self.assertRaisesRegex(ValueError, "period boundaries"):
            refine(samples(-.1), rough)

    def test_invalid_grid_and_short_windows(self):
        grid = tracking_grid([0, 3], 30, 10, 30)
        for bad in [{}, dict(grid, step=0), dict(grid, first=True), dict(grid, fps="30")]:
            with self.assertRaisesRegex(ValueError, "tracking grid"):
                synchronized_windows(Mock(), bad, 10)
        with self.assertRaisesRegex(ValueError, "rate"):
            tracking_grid([0, 3], 30, 0, 30)
        for ranges in [[], [(1, 2)]]:
            _, aligned = synchronized_windows(Mock(return_value=(ranges, [], False, None)), grid, 10)
            with self.assertRaisesRegex(ValueError, "empty synchronized"):
                aligned([], 30, 30)

    def test_fetch_never_replaces_unrelated_pointer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / models.KEYPOINT_MODEL
            path.parent.mkdir(parents=True)
            pointer = (b"version https://git-lfs.github.com/spec/v1\n"
                       b"oid sha256:" + b"0" * 64 + b"\nsize 123\n")
            path.write_bytes(pointer)
            with self.assertRaisesRegex(ValueError, "checkpoint hash mismatch"):
                models.verify(root, {models.KEYPOINT_MODEL: models.PARALLAX[models.KEYPOINT_MODEL]},
                              fetch=True)
            self.assertEqual(path.read_bytes(), pointer)

    def test_countdown_refinement(self):
        rough = SimpleNamespace(auto_start_s=6.5, teleop_start_s=31.5,
                                auto_s=20, teleop_s=140)
        def ticks(start, duration):
            return [(start + i + dt, duration - i - int(dt > 1))
                    for i in range(12) for dt in (.95, 1.05)]
        first = ticks(6.2, 20)
        first[5] = (first[5][0], None)
        fit = refine(first + ticks(30.3, 140), rough)
        self.assertAlmostEqual(fit["auto"]["start_s"], 6.2)
        self.assertAlmostEqual(fit["teleop"]["start_s"], 30.3)
        for second in ([], ticks(25, 140), ticks(40, 140)):
            with self.assertRaises(ValueError):
                refine(first + second, rough)

    def test_corner_retry_and_fallback(self):
        app = Mock()
        cfg = make_dataclass("Config", ["window", "jev_verify", "median_frames", "min_tags"])
        app._auto_calib_cfg.return_value = cfg((18., 180.), True, 31, 3)
        app.field_store.load_versions.return_value = []
        app._auto_calib_layout.return_value = {
            cam: SimpleNamespace(crop=(0, 0, 10, 10), masks=())
            for cam in ("main", "corner_left", "corner_right")}
        ready = SimpleNamespace(record={"status": "ready"}, calibration="pose")
        failed = SimpleNamespace(record={"status": "failed"}, calibration="invalid")
        solver = app.auto_calibrate
        solver.run_camera.side_effect = [ready, failed, failed, failed, failed, failed]
        solver.run_joint.return_value = {"corner_left": ready, "corner_right": failed}
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(calibrate(app, "video", "2026cur_qm8", Path(tmp)),
                             ["corner_left", "main"])
            self.assertEqual(app.field_store.save_version.call_count, 2)
            self.assertEqual(solver.run_camera.call_count, 6)
            self.assertEqual(solver.run_camera.call_args.kwargs["cfg"].min_tags, 6)
            solver.run_camera.side_effect = [failed] * 12
            with self.assertRaisesRegex(ValueError, "main calibration"):
                calibrate(app, "video", "2026cur_qm8", Path(tmp))
            self.assertEqual(app.field_store.save_version.call_count, 2)

    def test_clock_replay_binding(self):
        data = dict(sha256="video", samples=[[1, 1], [2, None], [3, 0]])
        self.assertEqual(clock_reads(data, "video"), [(1, 1), (3, 0)])
        with self.assertRaisesRegex(ValueError, "recording mismatch"):
            clock_reads(data, "other")
        for samples in ([], [[1, None]], [[0, 181]], [[2, 20], [1, 19]]):
            with self.assertRaises(ValueError):
                clock_reads(dict(data, samples=samples), "video")

    def test_export_requires_own_complete_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "id"
            directory.mkdir()
            video = directory / "video"
            video.write_bytes(b"video")
            app = SimpleNamespace(REPLAYS_DIR=directory.parent)
            match = dict(match_key="2026cur_qm8", alliances={"blue": [123]})
            request = dict(match=match, path=str(video), sha256=models.sha256(video))
            api = Mock()
            api.loader.build_match.return_value = (SimpleNamespace(), None)
            api._match_sync.return_value = {"match": dict(match, timeline={"video": {}},
                                                       robots=[dict(path=dict(frame=[42]))])}
            summary = dict(whole_match={"status": "complete"}, path_source="whole_match")
            meta = directory / "meta.json"
            meta.write_text(json.dumps(dict(summary=summary)))
            with self.assertRaisesRegex(ValueError, "periods"):
                export_replay(app, api, request, "id")
            summary["periods"] = [dict(label=p) for p in ("auto", "teleop")]
            meta.write_text(json.dumps(dict(summary=summary)))
            row = export_replay(app, api, request, "id")["match"]
            self.assertIn("fingerprint", row["timeline"]["video"])
            self.assertEqual(api.loader.build_match.call_args.args[2]["id"], "id")
            summary["whole_match"]["status"] = "failed"
            meta.write_text(json.dumps(dict(summary=summary)))
            with self.assertRaisesRegex(ValueError, "solution"):
                export_replay(app, api, request, "id")

    def test_fusion_conflicts_and_gaps(self):
        p = dict(frame=1, t=.11, x_m=1, y_m=1, track="1", team=1, alliance="red",
                 identity_confidence=.9, source="observed")
        for other, expected in [(1, 1), (2, None)]:
            samples = list(fuse({"a": [p, dict(p, source="held", t=.4)],
                                 "b": [dict(p, x_m=1.2, team=other)]}))
            self.assertEqual(len(samples), 1)
            robot, = samples[0]["robots"]
            self.assertEqual(robot["team"], expected)
            self.assertEqual(len(robot["evidence"]), 2)
        robots = next(fuse({"a": [p, dict(p, x_m=7, track="2")]}))["robots"]
        self.assertEqual([r["team"] for r in robots], [None, None])
        recovered = next(fuse({"main": [], "corner": [dict(p, identity_confidence=.4)]}))
        self.assertIsNone(recovered["robots"][0]["team"])

    def test_expired_lease_and_retry_limit(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        worker.setup(db)
        first = worker.claim(db, "a", 0, 1)
        self.assertIsNone(worker.claim(db, "a", 2, 1))
        second = worker.claim(db, "a", 302, 1)
        self.assertTrue(second)
        worker.finish(db, "a", first, {})
        worker.finish(db, "a", second, {"error": "timeout"})
        third = worker.claim(db, "a", 1e12, 1)
        self.assertTrue(third)
        worker.finish(db, "a", third, {"error": "timeout"})
        self.assertIsNone(worker.claim(db, "a", 1e13, 1))
        self.assertTrue(worker.claim(db, "b", 0, 1))

    def test_cascade_has_its_own_cached_jobs(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        worker.setup(db)
        db.execute("CREATE TABLE workspace(id INTEGER, snapshot TEXT)")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "game.mp4"
            video.write_bytes(b"video")
            (root / "config.yaml").write_text("test")
            state = dict(matches=[dict(match_key="game", alliances={})],
                         inputs=[dict(status="queued", matches=["game"], path=str(video),
                                      sha256=models.sha256(video), fps=30)])
            with patch("synoptic.worker.subprocess.run") as launch, \
                    patch("synoptic.worker.normalize", return_value={}) as normalize:
                for mode in (None, root, root, None):
                    worker.process(db, root, state, (root, root), 60, cascade_root=mode)
                self.assertEqual(launch.call_count, 2)
                self.assertNotIn("--cascade", launch.call_args_list[0].args[0])
                cmd = launch.call_args_list[1].args[0]
                self.assertEqual(cmd[cmd.index("--cascade") + 1], str(root))
                self.assertEqual(normalize.call_args.args[0]["cascade"], cascade.profile())
                self.assertNotIn("cascade", normalize.call_args_list[0].args[0])
                self.assertNotIn("--v2-planning", cmd)
                for planning in (True, True, False):
                    worker.process(db, root, state, (root, root), 60, cascade_root=root,
                                   v2_planning=planning)
                self.assertEqual(launch.call_count, 3)
                self.assertIn("--v2-planning", launch.call_args.args[0])
                self.assertEqual(normalize.call_args.args[0]["cascade"],
                                 dict(cascade.profile(), planning="v2"))
                with self.assertRaisesRegex(ValueError, "requires --cascade"):
                    worker.process(db, root, state, (root, root), 60, v2_planning=True)
                for combined in (False, True, True):
                    worker.process(db, root, state, (root, root), 60, fast=True, cascade_root=root,
                                   v2_planning=True, gap_only=True, min_gap_s=2,
                                   event_calibration=True, combined=combined)
                self.assertEqual(normalize.call_count, 5)
                req = normalize.call_args.args[0]
                self.assertEqual(req["profile"], models.COMBINED)
                self.assertNotIn("profile", normalize.call_args_list[-2].args[0])

    def test_workspace_worker_replay_restart_and_timeout(self):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("requires pyarrow")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.yaml").write_text("test")
            video = root / "2026cur_qm8.mp4"
            video.write_bytes(b"video")
            digest = models.sha256(video)
            models.verify(root, {video.name: digest})
            with self.assertRaises(ValueError):
                models.verify(root, {video.name: "wrong"})

            fps = 60

            def runner(cmd, **kwargs):
                out = Path(cmd[-1])
                result = dict(match_key=video.stem, sha256=digest, models=models.CRABBOTS,
                              revision=models.CRABBOTS_REV, calibrated_frac=.95, landmarks=20,
                              calibration_rms_px=2, field_m=[16, 8], seconds=42, fps=fps,
                              peak_allocated_bytes=123, frame_count=12870,
                              clock=dict(auto_start_s=6, teleop_start_s=30, auto_s=20, teleop_s=140))
                (out / "result.json").write_text(json.dumps(result))
                rows = [dict(frame=f, video_t_s=f/fps, match_time_s=0, track_id=1,
                             team=6497, alliance="red", x_m=1., y_m=2., calibrated=f!=363,
                             is_coasting=f==362, identity_confidence=.93)
                        for f in (0, 360, 362, 363)]
                rows.append(dict(rows[1], track_id=2, team=2724, calibrated=False))
                pq.write_table(pa.Table.from_pylist(rows), out / "tracks.parquet")

            def match():
                return json.loads((root / "event.json").read_text())["matches"][0]

            args = ["workspace", str(root), "--schedule", "matches/2026cur_qm8.json",
                    "--recordings", str(root), "--worker", str(root), str(root)]
            with patch("sys.argv", args), patch("synoptic.intake.inspect_video",
                    return_value=dict(sha256=digest, fps=60)), patch(
                    "synoptic.worker.subprocess") as process:
                run = process.run
                run.side_effect = runner
                self.assertEqual(workspace.main(), 0)
                self.assertEqual(workspace.main(), 0)
                self.assertEqual(run.call_count, 1)
                self.assertEqual(match()["analyses"][digest]["observations"], 1)
                report = root / match()["report"]
                self.assertTrue(report.exists())
                self.assertEqual(json.loads(report.with_name("paths.json").read_text())["named"], 1)
                insights = json.loads((root / "strategy.json").read_text())
                self.assertEqual(insights["briefings"][0]["measured"]["6497"]["auto"]["samples"], 1)
                self.assertTrue((root / "strategy.html").exists())
                archive = Path(tmp) / "backup"
                restored = Path(tmp) / "restored"
                snapshot(root, archive)
                snapshot(archive, restored, restore=True)
                with patch("sys.argv", ["workspace", str(restored)]):
                    self.assertEqual(workspace.main(), 0)
                self.assertEqual(json.loads((restored / "strategy.json").read_text()), insights)
                with patch("sys.argv", ["workspace", str(restored), "--recordings", str(root/"gone")]):
                    self.assertEqual(workspace.main(), 1)
                recovered = json.loads((restored / "event.json").read_text())["matches"][0]
                self.assertTrue(recovered["cached"])
                self.assertEqual(recovered["report"], match()["report"])
                with self.assertRaisesRegex(ValueError, "already exists"):
                    snapshot(archive, restored, restore=True)
                next(archive.rglob("observations.json")).write_text("[]")
                with self.assertRaisesRegex(ValueError, "corrupt observations"):
                    snapshot(archive, Path(tmp) / "bad", restore=True)
                self.assertFalse((Path(tmp) / "bad").exists())
                (root / "config.yaml").write_text("changed")
                run.side_effect = subprocess.TimeoutExpired("worker", 5)
                workspace.main()
                self.assertEqual(match()["analyses"][digest]["status"], "retry")
                self.assertTrue(match()["cached"])
                self.assertEqual(root / match()["report"], report)
                cached = json.loads((root / "strategy.json").read_text())
                self.assertEqual(cached["briefings"][0]["measured"], insights["briefings"][0]["measured"])

                def bad_calibration(cmd, **kwargs):
                    runner(cmd, **kwargs)
                    path = Path(cmd[-1]) / "result.json"
                    result = json.loads(path.read_text())
                    result["calibrated_frac"] = .1
                    path.write_text(json.dumps(result))

                (root / "config.yaml").write_text("bad calibration")
                run.side_effect = bad_calibration
                workspace.main()
                self.assertIn("calibration gate", match()["analyses"][digest]["error"])
                self.assertEqual(root / match()["report"], report)
                (root / "config.yaml").write_text("fixed")
                run.side_effect = runner
                workspace.main()
                self.assertFalse(match()["cached"])
                self.assertNotEqual(root / match()["report"], report)
                def combined(cmd, **kwargs):
                    if "synoptic.crabbots" not in cmd:
                        return
                    runner(cmd, **kwargs)
                    path = Path(cmd[-1]) / "result.json"
                    result = json.loads(path.read_text())
                    result.update(profile=models.COMBINED, cascade=cascade.profile(True),
                                  cascade_metrics={}, process_fps=rate, detector_tta=False,
                                  config_sha256="cfg", gpu="gpu", torch="torch")
                    if valid:
                        result["models"] = models.COMBINED_MODELS
                    path.write_text(json.dumps(result))

                def gaps(out, contract, tracks, result, minimum):
                    self.assertEqual(minimum, 2)
                    return tracks, dict(seconds=0, parallax_seconds=1, peak_allocated_bytes=1)

                run.side_effect = combined
                fps = 60000 / 1001
                rate = fps / 5
                with patch("sys.argv", args+["--cascade", str(root), "--combined-20261229"]), \
                        patch("synoptic.intake.inspect_video", return_value=dict(sha256=digest, fps=fps)), \
                        patch("synoptic.gap_detector.integrate", side_effect=gaps):
                    valid = False
                    workspace.main()
                    self.assertIn("wrong recording or pipeline", match()["analyses"][digest]["error"])
                    self.assertTrue(match()["cached"])
                    valid = True
                    (root / "config.yaml").write_text("wrong stride")
                    workspace.main()
                    self.assertIn("wrong combined configuration", match()["analyses"][digest]["error"])
                    self.assertTrue(match()["cached"])
                    rate = fps / 6
                    (root / "config.yaml").write_text("combined")
                    workspace.main()
                    self.assertEqual(match()["analyses"][digest]["profile"], models.COMBINED)
                    calls = run.call_count
                    workspace.main()
                    self.assertEqual(run.call_count, calls)
                run.side_effect = runner
                with patch("synoptic.intake.inspect_video", return_value=dict(sha256="new", fps=60)):
                    workspace.main()
                self.assertNotIn("report", match())

    def test_damaged_views_and_report_repair(self):
        db = sqlite3.connect(":memory:")
        db.row_factory = sqlite3.Row
        self.addCleanup(db.close)
        worker.setup(db)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            matches = [dict(match_key=f"2026a_qm{i}", alliances={"red": [1]}, scores={})
                       for i in range(2)]
            inputs = [dict(status="queued", sha256=view, fps=60, path=view,
                           matches=[matches[i]["match_key"]]) for i, view in [(0,"a"),(0,"b"),(1,"c")]]
            state = dict(matches=matches, inputs=inputs, pipeline="test", event_key="2026a", teams={})
            for key, req in worker.requests(state, "test"):
                path = root / req["path"]
                path.mkdir()
                p = dict(frame=1, t=0, x_m=1, y_m=2, track="1", alliance="red",
                         source="observed", identity_confidence=.9, team=1)
                (path/"observations.json").write_text(json.dumps([p]))
                worker.finish(db, key, worker.claim(db, key, 0, 1),
                              dict(run=path.name, observations=1, fps=60, field_m=[16,8],
                                   clock=dict(auto_s=20, teleop_s=140)))
            worker.publish(db, root, state)
            paths = (root / matches[0]["report"]).with_name("paths.json")
            paths.write_text("{")
            worker.publish(db, root, state)
            self.assertEqual(json.loads(paths.read_text())["named"], 1)
            paths.unlink()
            (root/"a"/"observations.json").write_text("[{}]")
            worker.publish(db, root, state)
            self.assertEqual(list(matches[0]["published_views"]), ["b"])
            (root / matches[0]["report"]).with_name("paths.json").write_text("bad")
            briefs = workspace.strategy.build(root, state)["briefings"]
            self.assertIn("error", briefs[0])
            self.assertTrue(briefs[1]["measured"])
            (root/"b"/"observations.json").unlink()
            worker.publish(db, root, state)
            self.assertNotIn("report", matches[0])
            self.assertIn("report", matches[1])
            db.execute("UPDATE analyses SET details='{' WHERE id=?", (key,))
            worker.publish(db, root, state)
            self.assertEqual(matches[1]["analyses"]["c"]["status"], "corrupt")
            self.assertTrue(matches[1]["cached"])
            matches[1]["alliances"]["red"] = [2]
            worker.publish(db, root, state)
            self.assertNotIn("report", matches[1])
