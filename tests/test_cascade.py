import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from synoptic import cascade, fusion, models
from synoptic.cascade import CascadeReader, Metrics, confident_read, profile


class CascadeTests(unittest.TestCase):
    def setUp(self):
        self.s1 = Mock()
        self.v6 = Mock()
        self.stats = Metrics()
        self.reader = CascadeReader(self.s1, self.v6, self.stats)
        self.red = (123, 4567, 890)
        self.blue = (101, 202, 303)
        self.clear = [-8., -.1, -11.]
        self.weak = [-15., -3., -22.]
        self.split = [math.log(.58), math.log(.4), -10.]

    def scores(self, candidates, rows):
        self.s1.scores.return_value = ([list(map(str, group)) for group in candidates], rows, [])

    def test_route_individual_crops_and_keep_order(self):
        candidates = [self.red, self.blue, self.blue, self.red]
        self.scores(candidates, [self.clear, self.weak, self.clear, self.split])
        self.v6.score_batch.return_value = [([1., 0., 0.], .67), ([0., 0., 1.], .05)]
        crops = ['a', 'b', 'c', 'd']
        result = self.reader.score_batch(crops, candidates, ['red', 'blue', 'blue', 'red'])
        self.s1.scores.assert_called_once_with(crops, [list(map(str, group)) for group in candidates])
        self.v6.score_batch.assert_called_once_with(['b', 'd'], [self.blue, self.red], ['blue', 'red'])
        self.assertAlmostEqual(sum(result[0][0]), 1)
        self.assertGreater(result[0][0][1], .98)
        self.assertAlmostEqual(result[0][1], math.exp(-.1 / 5))
        self.assertAlmostEqual(result[2][1], math.exp(-.1 / 4))
        self.assertEqual([result[1], result[3]], self.v6.score_batch.return_value)
        self.assertEqual((self.stats.crops, self.stats.accepted, self.stats.fallback), (4, 2, 2))
        self.assertEqual((self.stats.batches, self.stats.fallback_batches), (1, 1))

    def test_empty_and_all_clear_skip_fallback(self):
        self.assertEqual(self.reader.score_batch([], []), [])
        self.s1.scores.assert_not_called()
        self.scores([self.red], [self.clear])
        self.reader.score_batch(['a'], [self.red])
        self.v6.score_batch.assert_not_called()
        self.assertEqual(self.stats.fallback_batches, 0)

    def test_uncertainty_and_invalid_logits(self):
        for row in (self.split, self.weak, [float('nan'), -1., -3.], [-1., 1., -1.],
                    [-math.inf] * 3):
            self.assertIsNone(confident_read(['1', '2', '3'], row))
        self.scores([self.red], [self.weak])
        self.v6.score_batch.return_value = []
        with self.assertRaisesRegex(ValueError, 'v6 batch'):
            self.reader.score_batch(['a'], [self.red])

    def test_roster_mismatch_is_an_error(self):
        self.scores([self.blue], [self.clear])
        with self.assertRaisesRegex(ValueError, 'S1 roster'):
            self.reader.score_batch(['a'], [self.red])
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            self.reader.score_batch(['a'], [], [])

    def test_sequence_and_roster_confidence_are_independent(self):
        teams = ['123', '4567', '890']
        self.assertIsNotNone(confident_read(teams, [math.log(.50), -20., -20.]))
        self.assertIsNone(confident_read(teams, [math.log(.49), -20., -20.]))
        self.assertIsNone(confident_read(teams, [math.log(.96), math.log(.03), -20.]))
        self.assertIsNotNone(confident_read(teams, [math.log(.96), math.log(.01), -20.]))

    def test_import_rejects_wrong_reader_before_loading_tracks(self):
        result = dict(match_key='test', sha256='abc', models=models.CRABBOTS,
                      revision=models.CRABBOTS_REV, cascade=profile())
        request = dict(match=dict(match_key='test'), sha256='abc')
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / 'result.json').write_text(json.dumps(result))
            for expected in (None, dict(profile(), min_sequence=.1), profile(v2_planning=True)):
                with self.assertRaisesRegex(ValueError, 'wrong recording or pipeline'):
                    fusion.normalize(dict(request, cascade=expected), out)

    def test_v2_is_scoped_to_the_planning_pass(self):
        cfg = SimpleNamespace(data=Path("data"))
        native_picture = Mock(return_value="v2 crop")
        native_model = Mock(return_value=["v2 vector"])
        factory = Mock(return_value=native_model)
        pipeline = SimpleNamespace(robot_picture=native_picture, Embedder=factory)

        def first(cfg, field, feed, embedder, expected):
            return embedder([pipeline.robot_picture("frame", "box")])

        pipeline._first_pass = first
        s4_picture = Mock(return_value="S4 crop")
        s4 = Mock(return_value=["S4 vector"])
        with cascade._v2_planner(pipeline, self.stats), \
                patch.object(pipeline, "robot_picture", s4_picture), \
                patch.object(pipeline, "Embedder", Mock(return_value=s4)):
            self.assertEqual(pipeline._first_pass(cfg, None, None, s4, 1), ["v2 vector"])
            factory.assert_called_once_with(cfg.data / "models/appearance/v2/best.pt")
            native_model.assert_called_once_with(["v2 crop"])
            s4.assert_not_called()
            self.assertEqual(self.stats.v2_embeddings, 1)
            self.assertEqual(self.stats.embeddings, 0)
            self.assertIs(pipeline.robot_picture, s4_picture)
            self.assertIs(pipeline.Embedder(None), s4)
            native_model.side_effect = RuntimeError("failed embedding")
            with self.assertRaisesRegex(RuntimeError, "failed embedding"):
                pipeline._first_pass(cfg, None, None, s4, 1)
            self.assertIs(pipeline.robot_picture, s4_picture)
        self.assertIs(pipeline.robot_picture, native_picture)
        self.assertIs(pipeline._first_pass, first)
        self.assertIs(pipeline.Embedder, factory)
