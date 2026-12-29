import json
import sqlite3
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

from synoptic import corners, models, worker
from synoptic.__main__ import fingerprint
from synoptic.contract import Point
from synoptic.fusion import fuse


def main(frame, x=5, team=1):
    return Point(frame, frame / 60, str(team), team, "red", x, 3, "observed",
                 ("main",), .85, .9, None, None)


def corner(frame, x=5, team=1):
    return replace(main(frame, x, team), track=f"team:{team}", cameras=("corner_right",),
                   identity_confidence=None, detector_confidence=.95)


def fill(primary, donors, views=("corner_right",)):
    return corners.gap_fills(primary, donors, views, 60, (16.54, 8.07))


class CornerTests(unittest.TestCase):
    def test_preserve_measurements_replace_estimates_and_add_missing(self):
        estimate = replace(main(6, 4), source="interpolated", cameras=(), identity_confidence=0)
        rows = [main(0), estimate, main(60)]
        merged, changes, counts = fill(rows, iter([corner(12), corner(6), corner(0)]))
        self.assertEqual([p.frame for p in merged], [0, 6, 12, 60])
        self.assertEqual((merged[0], merged[-1]), (rows[0], rows[-1]))
        self.assertEqual(counts, dict(main_present=1, replaced=1, added=1))
        self.assertEqual(merged[1].track, estimate.track)
        self.assertEqual(merged[2].track, "corner:1")
        self.assertEqual(changes[0]["previous"], asdict(estimate))
        self.assertIsNone(changes[1]["previous"])
        self.assertEqual(merged[1].identity_confidence, rows[0].identity_confidence)
        self.assertEqual(merged[1].detector_confidence, .95)
        self.assertEqual(changes[0]["anchor_frame"], 0)
        robot, = next(fuse({"game": [asdict(merged[1])]}))["robots"]
        self.assertEqual(robot["team"], 1)
        self.assertEqual(robot["evidence"][0]["cameras"], ("corner_right",))

    def test_reject_unconfirmed_or_non_corner_samples(self):
        for attrs in [dict(cameras=("main",)), dict(cameras=("corner_left",)),
                      dict(cameras=("main", "corner_right")), dict(cameras=()),
                      dict(source="coasting"), dict(team=None), dict(detector_confidence=None),
                      dict(detector_confidence=.49), dict(y_m=-1)]:
            with self.subTest(attrs=attrs):
                proposals = [corner(6), replace(corner(12), **attrs)]
                self.assertEqual(fill([main(0)], proposals)[1], [])
        self.assertFalse(fill([main(0)], [corner(6), corner(12)], ())[1])

    def test_reject_ambiguous_occupancy_and_capacity(self):
        pair = [corner(6), corner(12)]
        for primary, other in [
            ([main(0)], pair),  # duplicate secondary claims
            ([main(0), main(6, 5.4, 2), main(12, 5.4, 2)], []),
            ([main(0), main(0, 5.1, 2)], [corner(6, 5.3, 2), corner(12, 5.3, 2)]),
            ([main(0)] + [main(f, x, t) for f in (6, 12)
                          for t, x in ((2, 1), (3, 2), (None, 3))], []),
        ]:
            self.assertFalse(fill(primary, pair + other)[1])

    def test_reject_unanchored_jumps_short_gaps_and_pause(self):
        pair = [corner(6), corner(12)]
        for primary in [[], [main(0, 10)], [main(0, team=2)], [main(0), main(24)],
                        [replace(main(0), identity_confidence=.4)], [main(360)],
                        [replace(main(0), t=3)]]:
            self.assertFalse(fill(primary, pair)[1])
        self.assertFalse(fill([main(0)], [corner(6), corner(54)])[1])
        self.assertFalse(fill([main(0)], [corner(6), corner(12, 9)])[1])
        with self.assertRaisesRegex(ValueError, "clock"):
            fill([main(0), replace(main(6), source="held", t=1)], pair)

    def test_import_rounded_rate_and_reject_mismatched_source_grid_and_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            directory = out / "parallax"
            directory.mkdir()
            video = out / "test.mp4"
            video.write_bytes(b"recording")
            digest = models.sha256(video)
            fps = 60000 / 1001
            grid = dict(first=0, frame_count=12000, step=6, fps=fps)
            clock = out / "clock_samples.json"
            clock.write_text(json.dumps(dict(sha256=digest, tracking_grid=grid)))
            result = dict(fps=fps, frame_count=12000, sha256=digest)
            roster = dict(red=[1, 2, 3], blue=[4, 5, 6])
            contract = dict(match_key="2026a_qm1", event_key="2026a", season=2026,
                            alliances=roster, field_m=[16, 8], video=dict(result),
                            clock=dict(start_frame=0, auto_end_frame=1199, teleop_frame=1300,
                                       auto_s=20, teleop_s=140))
            meta = dict(status="completed", error=None, match_key=contract["match_key"],
                        models=models.PARALLAX, revision=models.PARALLAX_REV, sha256=digest,
                        job="test", tracking_grid=dict(grid, parallax_step=6),
                        clock_sha256=models.sha256(clock), settings=dict(whole_match=True),
                        calibrated_views=["main", "corner_right"], seconds=12, peak_allocated_bytes=1)
            (directory / "result.json").write_text(json.dumps(meta))
            source = dict(fps=round(fps, 4), frame_count=12000, fingerprint=fingerprint(video))
            path = dict(frame=[6, 12], x=[5, 5], y=[3, 3], t=[.1, .2], cams=[2, 2],
                        det_conf=[.9, .9])
            export = dict(schema="frc-vision-scorer.scouting-match", schema_version=3,
                          year=2026, event_key="2026a", camera_legend=["main", "corner_right"],
                          path_frame=dict(field_m=[16, 8], units="m", perspective="absolute"),
                          match=dict(match_key="2026a_qm1", alliances=roster,
                                     timeline=dict(video=source),
                                     robots=[dict(path=path, team_number=1, alliance="red")]))

            def integrate():
                (directory / "match.json").write_text(json.dumps(export))
                return corners.integrate(out, contract, [main(0)], result, video)

            merged, info = integrate()
            self.assertEqual(len(merged), 3)
            self.assertEqual(info["fills"], 2)
            self.assertEqual(json.loads((directory / "match.json").read_text()), export)
            path["frame"][0] = 5
            with self.assertRaisesRegex(ValueError, "unaligned"):
                integrate()
            path["frame"][0] = 6
            for key, value in (("fps", 60), ("fingerprint", "other"), ("frame_count", 12001)):
                with patch.dict(source, {key: value}), self.assertRaisesRegex(ValueError, "video"):
                    integrate()
            clock.write_text(clock.read_text() + " ")
            with self.assertRaisesRegex(ValueError, "wrong corner run"):
                integrate()

    def test_worker_runs_sequentially_and_caches_separately(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        worker.setup(db)
        db.execute("CREATE TABLE workspace(id INTEGER, snapshot TEXT)")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "test.mp4"
            video.write_bytes(b"test")
            (root / "config.yaml").write_text("test")
            state = dict(matches=[dict(match_key="test", alliances={})],
                         inputs=[dict(path=str(video), sha256=models.sha256(video), fps=60,
                                      status="queued", matches=["test"])])
            with patch("synoptic.worker.subprocess.run") as launch, \
                    patch("synoptic.worker.normalize", return_value={}) as normalize:
                for enabled in (False, True, True, False):
                    worker.process(db, root, state, (root, root), 120, fast=True,
                                   cascade_root=root, v2_planning=True, corner_fill=enabled)
                self.assertEqual(launch.call_count, 3)
                first, second, third = launch.call_args_list
                self.assertNotIn("--export-clock", first.args[0])
                self.assertIn("--export-clock", second.args[0])
                self.assertIn("--v2-planning", second.args[0])
                self.assertIn("synoptic.parallax", third.args[0])
                self.assertEqual(third.kwargs["env"]["HF_HUB_OFFLINE"], "1")
                self.assertLessEqual(third.kwargs["timeout"], 120)
                command = third.args[0]
                out = Path(second.args[0][-1])
                self.assertEqual(command[command.index("--clock")+1], str(out / "clock_samples.json"))
                self.assertTrue(json.loads((out / "request.json").read_bytes())["corner_fill"])
                self.assertTrue(normalize.call_args.args[0]["corner_fill"])
                with self.assertRaisesRegex(ValueError, "requires --cascade"):
                    worker.process(db, root, state, (root, root), 120, corner_fill=True)
                for _ in range(2):
                    worker.process(db, root, state, (root, root), 120, fast=True,
                                   cascade_root=root, v2_planning=True, gap_only=True)
                self.assertEqual(launch.call_count, 5)
                sparse_main, sparse_corners = launch.call_args_list[3:]
                self.assertNotIn("--export-clock", sparse_main.args[0])
                self.assertIn("synoptic.gap_detector", sparse_corners.args[0])
                self.assertEqual(sparse_corners.args[0][-1], sparse_main.args[0][-1])
                self.assertTrue(normalize.call_args.args[0]["gap_only"])
                self.assertNotIn("corner_fill", normalize.call_args.args[0])
                with self.assertRaisesRegex(ValueError, "requires --cascade"):
                    worker.process(db, root, state, (root, root), 120, gap_only=True)
                with self.assertRaisesRegex(ValueError, "choose one"):
                    worker.process(db, root, state, (root, root), 120,
                                   cascade_root=root, gap_only=True, corner_fill=True)
                for threshold, reuse in ((2., False), (2., True), (2., True)):
                    worker.process(db, root, state, (root, root), 120, fast=True,
                                   cascade_root=root, v2_planning=True, gap_only=True,
                                   min_gap_s=threshold, event_calibration=reuse)
                self.assertEqual(launch.call_count, 9)
                self.assertNotIn("--calibration-cache", launch.call_args_list[6].args[0])
                self.assertEqual(launch.call_args.args[0][-2:],
                                 ["--calibration-cache", str(root / "event_calibrations")])
                self.assertEqual(normalize.call_args.args[0]["min_gap_s"], 2.)
                self.assertTrue(normalize.call_args.args[0]["event_calibration"])
                with self.assertRaisesRegex(ValueError, "require --gap-only"):
                    worker.process(db, root, state, (root, root), 120, min_gap_s=2)
