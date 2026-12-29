import unittest
from unittest.mock import Mock, patch

from synoptic.video_reads import Reader


class Frame:
    shape = (100, 200, 3)

    def __getitem__(self, slices):
        return tuple(s.indices(n)[:2] for s, n in zip(slices, self.shape))


class Vector(list):
    def argmax(self):
        return self.index(max(self))

    def tolist(self):
        return list(self)


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.embed = Mock(side_effect=lambda pictures: [Vector([float(i), .5])
                                                        for i in range(len(pictures))])
        self.crab, self.para = Mock(), Mock()
        models = (lambda frame, box: box, self.embed, self.crab, self.para)
        loader = patch("synoptic.video_reads._models", return_value=models)
        loader.start()
        self.addCleanup(loader.stop)
        self.reader = Reader({"red": [11, 12, None], "blue": [21, 22]})

    def test_batched_both_engines_and_independent_abstentions(self):
        rows = [
            dict(engine="crab", box=[10, 0, 80, 60], bumper_box=[20, 20, 60, 40],
                 camera="main", alliance="red"),
            dict(engine="para", box=[-40, 2, -10, 5], crab_read=[11, 1]),
            dict(engine="para", box=[160, 80, 210, 100], camera="corner", alliance="blue"),
            dict(engine="crab", box=[0, 0, 40, 40], alliance=None),
        ]
        self.crab.score_batch.return_value = [(Vector([.1, .9]), .2), (Vector([1., 0.]), .19),
                                              (Vector([.5, .5, 0., 0.]), .8)]
        self.para.read.return_value = [
            dict(abstain=True, team=None, p=.99),
            dict(abstain=False, team="22", p=.91),
            dict(abstain=False, team="11", p=.89),
        ]
        self.reader.enrich(Frame(), rows)
        self.embed.assert_called_once_with([(10, 0, 80, 60), (160, 80, 200, 100), (0, 0, 40, 40)])
        colours = ["red", "blue", None]
        self.crab.score_batch.assert_called_once_with(
            [((27, 41), (18, 61)), ((87, 100), (158, 200)), ((29, 40), (0, 41))],
            [[11, 12], [21, 22], [11, 12, 21, 22]], colours)
        self.para.read.assert_called_once_with(
            [((15, 45), (10, 70)), ((75, 100), (150, 200)), ((17, 44), (0, 50))],
            [{"red": ["11", "12"], "blue": ["21", "22"]}] * 3, colours)
        self.assertEqual([d["embedding"] for d in rows], [[0., .5], [], [1., .5], [2., .5]])
        self.assertEqual([d["crab_read"] for d in rows], [[12, .9], None, None, None])
        self.assertEqual([d["para_read"] for d in rows], [None, None, [22, .91], [11, .89]])

    def test_empty_small_and_missing_roster(self):
        self.reader.enrich(Frame(), [])
        self.embed.assert_not_called()
        small = dict(engine="para", box=[1, 0, 40, 7])
        self.reader.enrich(Frame(), [small])
        large = dict(engine="crab", box=[0, 0, 45, 45])
        Reader({"red": [], "blue": []}).enrich(Frame(), [large])
        for det in (small, large):
            self.assertEqual(det["embedding"], [0., .5])
            self.assertIsNone(det["crab_read"])
            self.assertIsNone(det["para_read"])
        self.crab.score_batch.assert_not_called()
        self.para.read.assert_not_called()

    def test_nonfinite_evidence_is_not_published(self):
        row = dict(engine="para", box=[0, 0, 50, 50], alliance="blue")
        self.embed.side_effect = None
        self.embed.return_value = [Vector([float("nan")])]
        self.crab.score_batch.return_value = [(Vector([.9, .1]), float("nan"))]
        self.para.read.return_value = [dict(abstain=False, team="21", p=float("nan"))]
        self.reader.enrich(Frame(), [row])
        self.assertEqual(row["embedding"], [])
        self.assertIsNone(row["crab_read"])
        self.assertIsNone(row["para_read"])
