import unittest
from pathlib import Path
from unittest.mock import patch

from synoptic.video_solvers import solve


ROSTER = {"red": [11, 12, 13], "blue": [21, 22, 23]}


def detection(engine, team, x, side="red"):
    return {"engine": engine, "camera": "main", "alliance": side, "score": .99,
            "box": [100*x, 0, 100*x + 50, 50], "x": x, "y": 2, "embedding": [1., 0.],
            "crab_read": None, "para_read": None,
            engine + "_read": [team, .99] if team else None}


class VideoSolvers(unittest.TestCase):
    def test_validation_and_empty(self):
        for version in (1, 2):
            self.assertEqual(solve(version, {100: []}, 30, ROSTER), {100: []})
            with self.assertRaises(ValueError):
                solve(version, {}, 0, ROSTER)
            with self.assertRaises(ValueError):
                solve(version, {}, 30, dict(ROSTER, red=[21, 12, 13]))
        with self.assertRaises(ValueError):
            solve(3, {}, 30, ROSTER)

    def exercise(self, version, engine):
        other = "para" if engine == "crab" else "crab"
        samples = {
            f: [detection(other, 11, 1), detection(engine, 13, 2),
                detection(engine, 22, 9, "blue")]
            for f in reversed(range(90, 150, 3))
        }
        samples[120] = []
        samples[123][1][engine + "_read"] = None
        samples[126][1]["camera"] = "corner"
        solved = solve(version, samples, 30, ROSTER)
        self.assertEqual(solved[120], [])
        self.assertEqual(solved[126][0]["camera"], "corner")
        self.assertNotIn("team", samples[90][1])
        for f in samples:
            if f == 120:
                continue
            self.assertEqual([d["team"] for d in solved[f]], [13, 22])
            self.assertEqual([d["x"] for d in solved[f]], [2, 9])
            self.assertTrue(all(isinstance(d["track"], str) for d in solved[f]))
        self.assertEqual(solved[90][0]["track"], solved[93][0]["track"])
        missing = {f: [dict(detection(engine, 999, 3), embedding=[])] for f in range(12)}
        out = solve(version, missing, 10, ROSTER)
        self.assertTrue(all(out[f][0]["team"] is None for f in missing))
        conflict = {f: [detection(other, 11, 1), detection(engine, 21, 2, "red"),
                        detection(engine, None, 5, None)] for f in range(12)}
        out = solve(version, conflict, 10, ROSTER)
        self.assertTrue(all(d["team"] is None for rows in out.values() for d in rows))
        self.assertEqual(out, solve(version, out, 10, ROSTER))
        target = ("web.field.hindsight.whole_match.solve" if version == 1
                  else "frctrack.tracking.offline.plan_match")
        with patch(target, side_effect=RuntimeError("solver failed")):
            with self.assertRaisesRegex(RuntimeError, "solver failed"):
                solve(version, samples, 30, ROSTER)

    @unittest.skipUnless(Path("parallax/web").exists(), "requires Parallax checkout")
    def test_whole_match(self):
        self.exercise(1, "crab")

    @unittest.skipUnless(Path("crab903736e/frctrack").exists(), "requires Crabbots checkout")
    def test_plan_match_and_tracklets(self):
        self.exercise(2, "para")
