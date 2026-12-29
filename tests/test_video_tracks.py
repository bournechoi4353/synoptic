import unittest
from copy import deepcopy

from synoptic.video_tracks import track


ROSTER = {"blue": [1, 2, 3], "red": [4, 5, 6]}


def fix(x, team=None, color="blue", camera="main", feature=(), confidence=.95):
    return dict(x=x, y=2, alliance=color, box=[10, 20, 30, 40], engine="crab",
                camera=camera, score=.8, team=team, embedding=list(feature),
                confidence=confidence if team else 0.)


class VideoTracks(unittest.TestCase):
    def test_cross_view_graph_and_sparse_grid(self):
        samples = {18: [dict(fix(1.4, 1, camera="corner"), engine="para")],
                   12: [fix(1)], 15: [], 21: []}
        original = deepcopy(samples)
        for version in (6, 7, 8, 9, 10, 13, 15):
            out = track(version, samples, 30, ROSTER)
            self.assertEqual(list(out), [12, 15, 18, 21])
            self.assertEqual(out[12][0]["track"], out[18][0]["track"])
            self.assertEqual(out[12][0]["team"], 1)
            self.assertEqual(out[18][0]["camera"], "corner")
            self.assertEqual(out[12][0]["source"], "observed")
            self.assertEqual(out[21], [])
            if version == 6:
                self.assertEqual(out[15], [])
            else:
                mid, = out[15]
                self.assertEqual(mid["source"], "interpolated")
                self.assertAlmostEqual(mid["x"], 1.2)
                self.assertNotIn("box", mid)
        self.assertEqual(samples, original)

    def test_occlusion_uses_motion_on_both_sides(self):
        samples = {0: [fix(1)], 1: [], 2: [fix(1.3), fix(1.6)],
                   3: [fix(.9), fix(1.9)]}
        for version, expected in [(6, 1.3), (7, 1.6)]:
            out = track(version, samples, 10, ROSTER)
            linked = next(r for r in out[2] if r["track"] == out[0][0]["track"])
            self.assertEqual(linked["x"], expected)

    def test_speed_acceleration_and_alliance_gates(self):
        for xs in ([0, 1], [0, .5, 0]):
            samples = {i: [fix(x)] for i, x in enumerate(xs)}
            for version, count in [(7, 1), (8, 2)]:
                out = track(version, samples, 10, ROSTER)
                self.assertEqual(len({rows[0]["track"] for rows in out.values()}), count)
        out = track(15, {0: [fix(1)], 1: [fix(1, color=None)],
                         2: [fix(1, color="red")]}, 10, ROSTER)
        self.assertNotEqual(out[0][0]["track"], out[2][0]["track"])

    def test_dynamic_occlusion_requires_context(self):
        samples = {0: [fix(0)], 1: [fix(.2), fix(.9, color="red")],
                   5: [], 9: [fix(1)], 10: [fix(1)]}
        self.assertFalse(track(8, samples, 10, ROSTER)[5])
        mid, = track(9, samples, 10, ROSTER)[5]
        self.assertAlmostEqual(mid["x"], .8)
        samples[1].pop()
        self.assertFalse(track(9, samples, 10, ROSTER)[5])

    def test_global_assignment_uses_alternatives_and_abstains_on_ties(self):
        samples = {0: [fix(0, 1), fix(4, 1)], 1: [fix(0, 2, confidence=.8), fix(4, 1)]}
        out = track(10, samples, 10, ROSTER)
        for rows in out.values():
            self.assertEqual({r["x"]: r["team"] for r in rows}, {0: 2, 4: 1})
        tied = track(10, {0: samples[0]}, 10, ROSTER)
        self.assertEqual([r["team"] for r in tied[0]], [None, None])
        for team in (None, 4, 999):
            self.assertIsNone(track(10, {0: [fix(1, team)]}, 10, ROSTER)[0][0]["team"])

    def test_position_first_then_appearance_reidentification(self):
        samples = {0: [fix(0, 1, feature=(1, 0)), fix(1, 2, feature=(0, 1))],
                   1: [fix(.2, 2), fix(.8, 1)], 2: [],
                   30: [fix(2, feature=(1, 0))], 31: [fix(2, feature=(1, 0))]}
        out = track(13, samples, 10, ROSTER)
        self.assertEqual(out[0][0]["track"], out[1][0]["track"])
        self.assertEqual(out[1][0]["x"], .2)
        self.assertEqual(out[30][0]["team"], 1)
        self.assertFalse(out[2])

    def test_multiple_hypotheses_future_motion_resolves_crossing(self):
        samples = {0: [fix(0), fix(.8)], 1: [fix(.38), fix(.42)], 2: [fix(.84), fix(-.04)]}
        out = track(15, samples, 10, ROSTER)
        first = out[0][0]["track"]
        self.assertEqual(next(r["x"] for r in out[1] if r["track"] == first), .42)
        self.assertEqual(next(r["x"] for r in out[2] if r["track"] == first), .84)

    def test_empty_and_invalid(self):
        self.assertEqual(track(6, {}, 30, ROSTER), {})
        self.assertEqual(track(15, {1: []}, 30, ROSTER), {1: []})
        for version, fps in [(11, 10), (6, 0), (7, float("nan"))]:
            with self.assertRaises(ValueError):
                track(version, {}, fps, ROSTER)
        with self.assertRaises(ValueError):
            track(10, {0: [fix(float("inf"))]}, 30, ROSTER)
