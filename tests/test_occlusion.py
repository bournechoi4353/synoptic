import unittest
from dataclasses import replace

from synoptic.contract import Point
from synoptic.occlusion import Policy, fuse


def robot(tick, x=1, source="observed"):
    return Point(frame=tick*6, t=tick/10, track="a", team=3128, alliance="blue",
                 x_m=x, y_m=1, source=source, cameras=("main",) if source == "observed" else (),
                 detector_confidence=None, identity_confidence=None, source_t=None,
                 tracker_confidence=None)


class Occlusion(unittest.TestCase):
    def test_boundaries_age_and_reacquisition(self):
        points = {i: [robot(i, source="held")] for i in range(6)}
        points[0] = [robot(0)]
        points[5] = [robot(5)]
        for nearest, kept in [(False, [0, 1, 5]), (True, [0, 1, 4, 5])]:
            bins, _ = fuse(points, {}, 3, Policy(cap=1, nearest=nearest))
            self.assertEqual([t for t in bins if bins[t]], kept)
        bins, _ = fuse(points, {}, 3, Policy(cap=10))
        self.assertFalse(bins[3])
        self.assertFalse(bins[4])

    def test_residual_stops_at_detection_and_phase(self):
        points = {i: [robot(i, source="interpolated")] for i in range(6)}
        points[3] = [robot(3)]
        corner = replace(robot(2, 1.8), cameras=("corner_left",))
        policy = Policy(radius=1, weight=.5, smooth=6, camera="corner")
        bins, stats = fuse(points, {2: [corner]}, 1, policy)
        self.assertEqual(stats["corrected"], 2)
        self.assertEqual(bins[2][0].source, "interpolated")
        self.assertAlmostEqual(bins[2][0].x_m, 1.4)
        self.assertTrue(1 < bins[1][0].x_m < 1.4)
        for i in (0, 3, 4, 5):
            self.assertEqual(bins[i], points[i])
        for rejected in ([robot(2)], [corner, corner], [replace(corner, source="coasting")],
                         [replace(corner, team=6773)], [replace(corner, t=.28)]):
            self.assertEqual(fuse(points, {2: rejected}, 1, policy)[0], points)

    def test_collision_and_streak(self):
        hidden = robot(0, source="held")
        visible = replace(robot(0, 1.3), team=6773, track="b")
        bins, _ = fuse({0: [hidden, visible]}, {}, 3, Policy(crowd=.6))
        self.assertEqual(bins[0], [visible])
        donors = {i: [robot(i)] for i in range(5)}
        policy = Policy(radius=1, missing=True, streak=3)
        bins, _ = fuse({2: [visible]}, donors, 2, policy)
        self.assertEqual(bins, {2: [visible], 3: donors[3], 4: donors[4]})
        donors[3] = [robot(3, 2)]
        self.assertEqual(fuse({}, donors, 2, policy)[0], {})

    def test_bridge_is_estimated_and_never_crosses_intermission(self):
        points = {1: [robot(1)], 3: [robot(3, 2)]}
        bins, _ = fuse(points, {}, 5, Policy(bridge=1))
        self.assertEqual(bins[2][0].source, "interpolated")
        self.assertEqual(bins[2][0].x_m, 1.5)
        self.assertEqual(bins[2][0].cameras, ())
        self.assertNotIn(2, fuse(points, {}, 2, Policy(bridge=1))[0])
