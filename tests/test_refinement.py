import unittest
from dataclasses import replace

from synoptic.contract import Point
from synoptic.occlusion import Policy, fuse
from synoptic.refinement import refine


OPTIONS = dict(radius=1.5, weight=.5, smooth=2, crowd=0, cap=None,
               camera="any", streak=1, bridge=0)


def robot(tick, x=1, team=1, source="observed"):
    return Point(frame=tick*6, t=tick/10, track=str(team), team=team,
                 alliance="blue", x_m=x, y_m=1, source=source,
                 cameras=("main",) if source == "observed" else (),
                 detector_confidence=None, identity_confidence=None,
                 tracker_confidence=None, source_t=None)


class Refinement(unittest.TestCase):
    def test_fallback_requires_repeated_main_evidence_without_corners(self):
        policy = dict(OPTIONS, mode="fallback", camera="corner", crowd=.6)
        held = robot(1, source="held")
        neighbor = robot(1, 1.5, 2)
        bins, _ = refine({1: [held, neighbor]}, {1: [robot(1, 1.2)]}, 5, policy)
        self.assertEqual(bins[1], [held, neighbor])
        donor = robot(1, 1.4)
        bins, _ = refine({1: [held]}, {1: [donor], 2: [robot(2, 1.4)]}, 5, policy)
        self.assertAlmostEqual(bins[1][0].x_m, 1.2)
        self.assertEqual(bins[1][0].source, "held")

    def test_base_matches_fusion_and_preserves_inputs(self):
        primary = {0: [robot(0, source="held")], 1: [robot(1)]}
        secondary = {2: [robot(2, team=2)]}
        options = dict(OPTIONS, cap=1)
        policy = dict(options, mode="base")
        expected = fuse(primary, secondary, 5, Policy(missing=True, nearest=True, **options))
        result = refine(primary, secondary, 5, policy)
        self.assertEqual(result, expected)
        self.assertEqual(result[0], {**primary, **secondary})
        self.assertEqual(policy, dict(options, mode="base"))

    def test_crossing_checks_blocked_competitors_and_camera(self):
        held = robot(0, source="coasting")
        other = robot(0, 1.2, team=2)
        policy = dict(OPTIONS, mode="conflict")
        bins, stats = refine({0: [held]}, {0: [other]}, 5, policy)
        self.assertEqual(bins[0], [])
        self.assertEqual(stats["conflict"], 1)
        for change in (dict(camera="corner"), dict(streak=2)):
            bins, _ = refine({0: [held]}, {0: [other]}, 5, {**policy, **change})
            self.assertEqual(bins[0], [held])
        # Close but unambiguous agreement with our own detection.
        bins, _ = refine({0: [held]}, {0: [robot(0), robot(0, 1.6, 2)]}, 5, policy)
        self.assertEqual(bins[0], [held])

    def test_both_filters_simultaneously_without_touching_measurements(self):
        a = robot(1, source="held")
        b = robot(1, 1.5, 2, "held")
        measured = robot(1, 4, 3)
        rows = [a, b, measured, robot(1, 6, 4, "held")]
        bins, stats = refine({1: rows}, {}, 5, dict(OPTIONS, mode="both"))
        self.assertEqual(bins[1], [measured])
        self.assertIs(bins[1][0], measured)
        self.assertEqual(stats, {"conflict": 2, "unsupported": 1})
        self.assertEqual(len(rows), 4)

    def test_anchor_needs_direct_same_phase_support_and_feasible_motion(self):
        policy = dict(OPTIONS, mode="anchor")
        held = robot(11, source="held")
        for fixes, keep in [
                ({12: [robot(12)]}, True),
                ({10: [robot(10)]}, False),
                ({12: [robot(12, team=2)]}, False),
                ({12: [robot(12), robot(12, 3)]}, False),
                ({12: [replace(robot(12), alliance="red")]}, False),
                ({12: [robot(12, source="held")], 22: [robot(22)]}, False),
                ({21: [robot(21)]}, True)]:
            bins, _ = refine({11: [held], **fixes}, {}, 11, policy)
            self.assertEqual(bins[11], [held] if keep else [])
        bins, _ = refine({10: [robot(10)], 11: [held], 12: [robot(12, 4)]}, {}, 5, policy)
        self.assertFalse(bins[11])

    def test_blend_and_bridge_stay_estimates(self):
        primary = {0: [robot(0)], 1: [robot(1, source="held")],
                   2: [robot(2)], 4: [robot(4)]}
        bins, stats = refine(primary, {1: [robot(1, 1.6)]}, 5,
                             dict(OPTIONS, mode="both", bridge=1))
        self.assertEqual(bins[1][0].source, "held")
        self.assertAlmostEqual(bins[1][0].x_m, 1.3)
        self.assertEqual(bins[3][0].source, "interpolated")
        self.assertEqual(stats, {"corrected": 1, "bridged": 1})

    def test_invalid_selection(self):
        for policy in (dict(OPTIONS, mode="other"), dict(OPTIONS, mode="base", camera="bad")):
            with self.assertRaises(ValueError):
                refine({}, {}, 5, policy)
