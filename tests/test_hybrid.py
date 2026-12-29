import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from synoptic import adapters
from synoptic.__main__ import load
from synoptic.contract import point
from synoptic.evaluate import compare
from synoptic.hybrid import combine, combine_with_evidence, selective


MATCH = json.loads((Path(__file__).resolve().parents[1] / "matches/2026cur_qm8.json").read_bytes())


def sample(team=3128, x=1, frame=378, alliance="blue"):
    return point(MATCH, frame, "3", team, alliance, x, 2, "observed", ("main",), identity=.9)


class Hybrid(unittest.TestCase):
    def test_selective_requires_unique_measured_agreement(self):
        estimated = replace(sample(), source="coasting")
        donor = replace(sample(x=1.2), identity_confidence=None)
        result, = selective([estimated], [donor])
        self.assertEqual(result, replace(donor, track="secondary:3"))
        for other in ([sample(6773)], [estimated], [sample(x=3)], [donor, sample(6773)],
                      [donor, sample(x=5)], [sample(frame=379)]):
            self.assertEqual(list(selective([estimated], other)),
                             [replace(estimated, track="primary:3")])
        self.assertEqual(list(selective([sample()], [donor]))[0].x_m, 1)

    def test_adapters_to_evaluator(self):
        export = dict(schema="frc-vision-scorer.scouting-match", schema_version=3,
                      event_key="2026cur", year=2026, camera_legend=["corner_left"],
                      path_frame=dict(units="m", perspective="absolute", field_m=MATCH["field_m"]),
                      match=dict(match_key=MATCH["match_key"], alliances=MATCH["alliances"],
                                 timeline=dict(video=MATCH["video"]),
                                 robots=[dict(team_number=3128, alliance="blue",
                                              path=dict(frame=[378], t=[5], x=[1.2], y=[2],
                                                        cams=[1], tracker_prob=[.96]))]))
        with tempfile.TemporaryDirectory() as folder:
            csv = Path(folder) / "tracks.csv"
            csv.write_text(
                "frame,video_t_s,match_time_s,track_id,team,alliance,x_m,y_m,identity_confidence,is_coasting\n"
                "378,6.3,1,3,,blue,1,2,0,False\n")
            crab = list(adapters.crabbots(MATCH, csv))
        par = list(adapters.parallax(MATCH, export))
        run = combine(iter(crab), iter(par))
        self.assertEqual(run, [replace(crab[0], track="primary:3", team=3128, identity_confidence=None)])
        self.assertIsNone(crab[0].team)
        record, = combine_with_evidence(crab, par)
        self.assertEqual(record.point, run[0])
        self.assertEqual(record.decision, "recovered")
        self.assertEqual(record.primary, tuple(crab))
        self.assertEqual(record.secondary, tuple(par))
        self.assertIs(record.position_source, crab[0])
        self.assertIs(record.identity_source, par[0])
        report = compare([sample()], {"hybrid": run})
        self.assertEqual(report["hybrid"]["observed"]["0.5m"]["correct"], 1)

    def test_conflicts_and_duplicate_claims(self):
        for other in (sample(6773), sample(x=3)):
            run = combine([sample()], [other])
            self.assertEqual(len(run), 1 if other.team == 6773 else 2)
            self.assertTrue(all(p.team is None and p.identity_confidence is None for p in run))
        self.assertEqual(combine([sample()], [sample()])[0].team, 3128)
        self.assertEqual([p.team for p in combine([sample(), sample(x=4)], [sample(6773)])],
                         [None, None])

    def test_normalized_runs_scope_track_ids_and_do_not_join_evaluator_bins(self):
        # Tracks may share an ID across runs. Adjacent frames share an
        # evaluation bin, but the later label cannot name the earlier point.
        first = sample(None)
        later = sample(frame=379)
        distant = sample(6773, x=4)
        with self.assertRaisesRegex(ValueError, "duplicate track/frame"):
            load([first, distant])
        left = load([first])
        right = load([later, distant])
        run = combine(left, right)
        self.assertEqual(load(run), run)
        self.assertEqual(run, combine(left, right))
        self.assertEqual([p.team for p in run], [None, 6773, 3128])
        self.assertEqual(int(first.t * 10), int(later.t * 10))
        # Frame 378 is closer to the bin center (0.05 s) than frame 379.
        report = compare([sample()], {"hybrid": run})
        self.assertEqual(report["hybrid"]["observed"]["0.5m"]["unnamed"], 1)

    def test_spatial_gate_and_provenance(self):
        anchor = replace(sample(None, x=0), track="camera:3", detector_confidence=.87)
        donor = replace(sample(x=.8), cameras=("corner_left",), tracker_confidence=.99)
        record, = combine_with_evidence([anchor], [donor])
        self.assertIs(record.position_source, anchor)
        self.assertIs(record.identity_source, donor)
        self.assertEqual(record.point, replace(anchor, track="primary:camera:3",
                                               team=3128, identity_confidence=.9))
        outside = replace(donor, x_m=.801)
        first, second = combine_with_evidence([anchor], [outside])
        self.assertIsNone(first.identity_source)
        self.assertIs(second.position_source, outside)
        self.assertIs(second.identity_source, outside)
        conflict, = combine_with_evidence([sample(6773)], [donor])
        self.assertIsNone(conflict.identity_source)

    def test_crossing_is_not_resolved_by_order_or_labels(self):
        pair = [sample(), replace(sample(6773, 2), track="4")]
        for a, b in ((pair, [sample(x=1.5)]), ([sample(x=1.5)], pair[::-1])):
            records = combine_with_evidence(a, b)
            self.assertEqual({r.point.x_m for r in records}, {1, 2})
            self.assertTrue(all(r.decision == "ambiguous" and r.point.team is None for r in records))

    def test_time_alliance_and_missing_runs(self):
        self.assertEqual(combine([], [None]), [])
        result = combine([sample(frame=379)], [sample(), sample(6497, alliance="red")])
        self.assertEqual([p.frame for p in result], [378, 378, 379])
        self.assertEqual({p.team for p in result}, {3128, 6497})
        self.assertNotEqual(result[0].track, result[-1].track)
        with self.assertRaisesRegex(ValueError, "play time"):
            combine([sample()], [replace(sample(), t=99)])

    def test_estimates_never_supply_a_measured_identity(self):
        for source in ("interpolated", "held", "coasting", "unknown"):
            estimate = replace(sample(), source=source, cameras=())
            observed = sample(None, 1.3)
            result, = combine([estimate], [observed])
            self.assertEqual(result, replace(observed, track="secondary:3", identity_confidence=None))
            evidence, = combine_with_evidence([estimate], [observed])
            self.assertIs(evidence.position_source, observed)
            self.assertIsNone(evidence.identity_source)
            self.assertEqual(combine([], [estimate])[0].source, source)
