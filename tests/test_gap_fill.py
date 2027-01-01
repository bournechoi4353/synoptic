import json
import sqlite3
import tempfile
import unittest
from dataclasses import asdict, replace
from math import hypot
from pathlib import Path
from unittest.mock import patch

from synoptic import backup, fusion, gap_fill, models, worker, workspace
from synoptic.contract import Point

FPS, FIELD = 10, [16., 8.]


def robot(frame, x, y=4., source="observed", team=1, **changes):
    p = Point(frame, frame / FPS, "a", team, "red", x, y, source,
              ("main",) if source == "observed" else (), None, 1. if source == "observed" else 0., None, None)
    return replace(p, **changes)


def gap(seconds, before=1., after=1., length=4., x=3., y=4.):
    """One second of sightings, a gap filled with a straight line, one second of sightings."""
    a, b = 10, 10 + round(seconds * FPS)
    points = [robot(f, x + before * (f - a) / FPS, y) for f in range(a + 1)]
    points += [robot(f, x + length * (f - a) / (b - a), y, "interpolated") for f in range(a + 1, b)]
    return points + [robot(f, x + length + after * (f - b) / FPS, y) for f in range(b, b + 11)], a, b


class GapFillTest(unittest.TestCase):
    def refill(self, points):
        result, counts = gap_fill.refill(points, FPS, FIELD)
        self.assertEqual([p for p in result if p.source == "observed"],
                         [p for p in points if p.source == "observed"])
        self.assertLessEqual({(p.frame, p.track) for p in result}, {(p.frame, p.track) for p in points})
        return {p.frame: p for p in result}, counts

    def test_short_gap_keeps_the_estimate(self):
        points, a, b = gap(2)
        filled, counts = self.refill(points)
        self.assertEqual(counts, dict(kept=19))
        for p in points[a + 1:b]:
            self.assertEqual(filled[p.frame], replace(p, identity_confidence=1.))

    def test_curve_uses_the_speed_on_both_sides(self):
        points, a, b = gap(4, before=3, after=0)
        filled, counts = self.refill(points)
        self.assertEqual(counts, dict(curve=39))
        line = {p.frame: p.x_m for p in points}
        self.assertTrue(all(filled[f].source == "interpolated" and not filled[f].cameras for f in range(a + 1, b)))
        self.assertTrue(all(filled[f].x_m > line[f] for f in range(a + 1, b)))
        # Halfway: the line's middle and an eighth of 3 m/s over 2 s.
        self.assertAlmostEqual(filled[30].x_m, 5 + 3 * 2 / 8)

    def test_long_gap_has_an_unknown_middle(self):
        points, a, b = gap(5)
        self.assertEqual(self.refill(points)[1], dict(curve=49))
        points, a, b = gap(8)
        filled, counts = self.refill(points)
        self.assertEqual(counts, dict(curve=50, unknown=29))
        self.assertEqual([f for f in range(a, b) if f not in filled], list(range(a + 26, b - 25)))

    def test_one_side_and_the_pause(self):
        points = [robot(0, 3)] + [robot(f, 3, source="held") for f in range(1, 40)]
        filled, counts = self.refill(points)
        self.assertEqual(counts, dict(kept=25, unknown=14))
        self.assertEqual(filled[25].source, "held")
        # Three seconds of pause pass in the video but not on the match clock.
        points, a, b = gap(4)
        points = [replace(p, t=p.t - 3) if p.frame >= 30 else p for p in points]
        self.assertEqual(self.refill(points)[1], dict(kept=39))
        self.assertEqual(gap_fill.refill([robot(5, 3, source="held")], FPS, FIELD), ([], dict(unknown=1)))

    def test_field_and_speed(self):
        # Driving at the wall at 4 m/s, seen again at the same place.
        points, a, b = gap(4, before=4, after=-4, length=0, x=15)
        filled, counts = self.refill(points)
        self.assertEqual(counts, dict(line=39))
        self.assertTrue(all(filled[f].x_m == 15 for f in range(a, b)))
        # The line needs 5.5 m/s. The curve would need more than 6.
        points, a, b = gap(2.5, before=0, after=0, length=13.75, x=1)
        self.assertEqual(self.refill(points)[1], dict(line=24))
        points, a, b = gap(2.1, length=13, x=1)
        self.assertEqual(self.refill(points)[1], dict(too_fast=20))

    def test_never_outside_or_too_fast(self):
        for before in range(-6, 7, 2):
            for after in range(-6, 7, 2):
                for seconds in (2.1, 3, 5, 9):
                    points, a, b = gap(seconds, before, after, length=3, x=7)
                    filled, _ = self.refill(points)
                    for f in range(a, b):
                        if f in filled and f + 1 in filled:
                            p, q = filled[f], filled[f + 1]
                            self.assertTrue(0 <= p.x_m <= 16)
                            self.assertLess(hypot(p.x_m - q.x_m, p.y_m - q.y_m) * FPS, 6.2)

    def test_speed_ignores_other_cameras_and_jumps(self):
        history = [robot(f, f / 10) for f in range(11)]
        self.assertAlmostEqual(gap_fill.velocity(history, 10, -1, FPS)[0], 1)
        self.assertAlmostEqual(gap_fill.velocity(history, 0, 1, FPS)[0], 1)
        corner = [replace(p, cameras=("corner_left",)) for p in history[:-1]] + history[-1:]
        self.assertIsNone(gap_fill.velocity(corner, 10, -1, FPS))
        self.assertIsNone(gap_fill.velocity([replace(p, x_m=8 * p.x_m) for p in history], 10, -1, FPS))
        self.assertIsNone(gap_fill.velocity(history[-1:], 0, -1, FPS))

    def test_robots_are_kept_apart(self):
        points, a, b = gap(4)
        other = [replace(p, track="b", team=2, x_m=p.x_m + 2) for p in points if p.source == "observed"]
        nameless = [replace(p, track="c", team=None, y_m=1.) for p in points]
        result, counts = gap_fill.refill(points + other + nameless, FPS, FIELD)
        self.assertEqual(counts, dict(curve=78))
        self.assertEqual([p.y_m for p in result if p.track == "c" and p.source != "observed"], [1.] * 39)

    def test_nameless_estimate_uses_the_named_sightings_of_its_track(self):
        points, a, b = gap(4)
        points = [replace(p, team=None) if p.source != "observed" else p for p in points]
        filled, counts = self.refill(points)
        self.assertEqual(counts, dict(curve=39))
        self.assertTrue(all(filled[f].team is None for f in range(a + 1, b)))

    def test_replay_marks_estimates_and_skips_seen_robots(self):
        rows = [asdict(robot(f, 3, source="interpolated", team=t, track=str(t), y_m=y, identity_confidence=c))
                for f, t, y, c in ((0, 1, 1., 1.), (0, 2, 4., .5), (1, 1, 1., 1.), (2, 1, 1., 1.))]
        frames = [dict(tick=1, robots=[dict(team=1, alliance="red", x_m=9., y_m=1.)]),
                  dict(tick=2, robots=[dict(team=None, alliance="red", x_m=3.5, y_m=1.)])]
        self.assertEqual(gap_fill.replay(frames, {"v": rows}), [dict(tick=0, robots=[
            dict(x_m=3, y_m=1., alliance="red", team=1, source="interpolated", view="v", frame=0),
            dict(x_m=3, y_m=4., alliance="red", team=None, source="interpolated", view="v", frame=0)])])


class WorkerTest(unittest.TestCase):
    def publish(self, root, tracks, **options):
        """Run the worker on given tracks and return the published files."""
        (root / "config.yaml").write_text("")
        video = root / "match.mp4"
        video.write_bytes(b"video")
        db = sqlite3.connect(root / "event.sqlite")
        self.addCleanup(db.close)
        db.row_factory = sqlite3.Row
        db.execute("CREATE TABLE workspace(id INTEGER PRIMARY KEY, snapshot TEXT)")
        db.execute("INSERT INTO workspace VALUES (1, '{}')")
        worker.setup(db)
        state = dict(matches=[dict(match_key="2031xx_qm1", alliances=dict(red=[1, 2, 3], blue=[4, 5, 6]))],
                     inputs=[dict(status="queued", matches=["2031xx_qm1"], sha256=models.sha256(video),
                                  path=str(video), fps=FPS)])
        clock = dict(auto_s=15, teleop_s=135)
        main = (dict(field_m=FIELD, seconds=1, peak_allocated_bytes=0), dict(clock=clock, field_m=FIELD,
                                                                          video=dict(fps=FPS)), tracks)
        with patch.object(worker.subprocess, "run"), patch.object(fusion, "load_main", return_value=main):
            worker.process(db, root, state, (root, root), 60, **options)
        worker.publish(db, root, state)
        match = state["matches"][0]
        self.assertNotIn("report_error", match)
        report = root / match["report"]
        record = next(iter(match["analyses"].values()))
        return db, root / record["run"], report.with_name("paths.json").read_text(), report.read_text(), record

    def test_opt_in(self):
        tracks, a, b = gap(8)
        with tempfile.TemporaryDirectory() as tmp:
            roots = [Path(tmp) / name for name in ("off", "on")]
            for root in roots:
                root.mkdir()
            _, off, paths, page, record = self.publish(roots[0], tracks)
            self.assertFalse((off / "filled.json").exists())
            self.assertNotIn("gap_fill", record)
            self.assertNotIn("fill_gaps", json.loads((off / "request.json").read_text()))
            self.assertNotIn("filled", json.loads(paths))
            self.assertNotIn("filled", page)
            db, on, filled_paths, page, record = self.publish(roots[1], tracks, fill_gaps=True)
            self.assertEqual(record["gap_fill"], dict(positions=50, counts=dict(curve=50, unknown=29)))
            self.assertEqual((on / "observations.json").read_bytes(), (off / "observations.json").read_bytes())
            data = json.loads(filled_paths)
            self.assertEqual(data["frames"], json.loads(paths)["frames"])
            ticks = [f["tick"] for f in data["filled"]]
            self.assertEqual(ticks, [*range(a + 1, a + 26), *range(b - 25, b)])
            self.assertTrue(all(r["source"] == "interpolated" and r["team"] == 1
                                for f in data["filled"] for r in f["robots"]))
            self.assertIn("filled.get(tick)", page)
            self.assertIn("position is unknown", page)
            self.assertEqual([p.name for p in backup.artifacts(db)], ["observations.json", "filled.json"])

    def test_damaged_estimates_are_not_published(self):
        tracks, _, _ = gap(4)
        with tempfile.TemporaryDirectory() as tmp:
            db, run, _, _, record = self.publish(Path(tmp), tracks, fill_gaps=True)
            match = dict(alliances=dict(red=[1, 2, 3], blue=[4, 5, 6]))
            record["clock"] = dict(auto_s=15, teleop_s=135)
            self.assertEqual(len(worker.estimates(Path(tmp), match, record)), 39)
            rows = json.loads((run / "filled.json").read_text())
            for bad in (rows[1:], [dict(rows[0], source="observed"), *rows[1:]]):
                (run / "filled.json").write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    worker.estimates(Path(tmp), match, record)

    def test_command_line(self):
        argv = ["workspace", "event", "--worker", "code", "data", "--fill-gaps"]
        with patch("sys.argv", argv), patch.object(workspace, "run") as run:
            workspace.main()
            self.assertTrue(run.call_args.args[0].fill_gaps)
        with patch("sys.argv", ["workspace", "event", "--fill-gaps"]), patch("sys.stderr"), \
                self.assertRaises(SystemExit):
            workspace.main()


if __name__ == "__main__":
    unittest.main()
