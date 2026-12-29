import unittest

from synoptic.v1_trials import bridge, confirm, consensus, consolidate, smooth, supplement


def row(x, team=1, camera="main", **kw):
    return dict(x=x, y=0., team=team, alliance="red", camera=camera,
                box=[x, 0, 1, 2], **kw)


class Refinements(unittest.TestCase):
    def test_conflict_abstention_does_not_delete_positions(self):
        paths = {f: [row(1)] for f in (0, 6, 60)}
        main = {0: [row(1, 2)], 6: [row(1)], 60: []}
        results = dict(consensus(paths, paths, main, 60))
        for variant, expected in (("V1i", [None, 1, 1]), ("V1j", [None, 1, None]),
                                  ("V1k", [None, None, 1])):
            self.assertEqual([rows[0]["team"] for rows in results[variant].values()], expected)
        self.assertEqual(paths[0][0]["team"], 1)

    def test_only_supplement_abstentions(self):
        rows = [row(0, crab_read=read, para_read=(2, .9)) for read in (None, (1, .7))]
        result = supplement({3: rows})[3]
        self.assertEqual([d["crab_read"][0] for d in result], [2, 1])
        self.assertIsNone(rows[0]["crab_read"])

    def test_bracket_not_extrapolation(self):
        paths = {0: [row(0)], 6: [], 12: [row(.4)], 18: [], 120: [row(1)]}
        def repair():
            return bridge(paths, 60, {"red": [1, 2]}, estimate=True)
        self.assertEqual(repair()[6][0]["source"], "interpolated")
        self.assertEqual(repair()[18], [])
        paths[6] = [row(.2, None, crab_read=(2, .99))]
        self.assertIsNone(repair()[6][0]["team"])
        paths[6] = [row(.2, None)]
        self.assertEqual(repair()[6][0]["team"], 1)
        self.assertIsNone(paths[6][0]["team"])
        paths[0].append(row(.3, 2))
        paths[12].append(row(.5, 2))
        self.assertIsNone(repair()[6][0]["team"])

    def test_duplicate_view_and_ambiguous_neighbour(self):
        paths = {0: [row(1), row(1.5, None, "corner_left")]}
        result = consolidate(paths)[0]
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result[0]["x"], 1.15)
        self.assertEqual(paths[0][0]["x"], 1)
        paths[0].append(row(2, 2))
        self.assertEqual(len(consolidate(paths)[0]), 3)

    def test_symmetric_filter(self):
        paths = {0: [row(0)], 6: [row(.8)], 12: [row(0)]}
        self.assertAlmostEqual(smooth(paths, 60)[6][0]["x"], .2)
        self.assertEqual(paths[6][0]["x"], .8)
        paths[60] = paths.pop(12)
        self.assertEqual(smooth(paths, 60)[6][0]["x"], .8)

    def test_distant_main_requires_temporal_support(self):
        paths = {f: [row(0, 1, "corner_right"), row(2.5, None)] for f in (0, 6, 12)}
        main = {f: [row(2.5)] for f in paths}
        result = confirm(paths, main, 60, temporal=True)
        self.assertEqual(result[6], main[6])
        self.assertEqual(result[0], paths[0])
        self.assertEqual(confirm(paths, main, 60, temporal=False), paths)
        paths[6].append(row(2.6, 2))
        self.assertEqual(confirm(paths, main, 60, temporal=True), paths)
