import json
from pathlib import Path
import tempfile
import unittest

from synoptic import actions, fusion


class ActionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.match = dict(match_key="2026abc_qm1", report="index.html",
                          alliances=dict(red=[1, 2, 3], blue=[4, 5, 6]),
                          scores=dict(red=175, blue=0))
        self.state = dict(event_key="2026abc", matches=[self.match])
        self.paths = self.root / "paths.json"
        self.pieces = self.root / "pieces.json"
        self.view = dict(clock=dict(auto_s=20, teleop_s=140), field_m=[16, 8])
        self.obs = [dict(piece="ball", tick=t, view="cam", frame=100+t, source="observed",
                         confidence=.92, state=s, x_m=x, y_m=2)
                    for t, (s, x) in enumerate([("carried", 1)]*3 + [("flight", 2), ("flight", 3)]
                                               + [("carried", 4)]*3 + [("flight", 5),
                                                  ("flight", 6), ("hub", 7)])]
        self.publish([(t, 1) for t in range(11)])

    def publish(self, ticks, ambiguous=False):
        points = []
        for tick, x in ticks:
            for team, pos, y in [(1, x, 2), (2, 4, 2), (4, x, 3), (None, 1 if ambiguous else 11, 2)]:
                points.append(dict(t=(tick+.5)/10, frame=100+tick, source="observed",
                                   track=str(team), team=team, identity_confidence=.9,
                                   alliance="blue" if team == 4 else "red", x_m=pos, y_m=y))
        data = dict(match_key=self.match["match_key"], views={"cam": self.view},
                    frames=list(fusion.fuse({"cam": points})))
        self.paths.write_text(json.dumps(data))

    def build(self, observations=None):
        if observations is not None:
            self.pieces.write_text(json.dumps(dict(version=1, match_key=self.match["match_key"],
                                                   observations=observations)))
        report = actions.build(self.root, self.state)
        json.dumps(report, allow_nan=False)
        return report["matches"][0]

    def test_fused_motion(self):
        self.publish(list(enumerate([7.2, 8, 8.8, 8, 7.2])) + [(1300, 1), (1301, 1.6)])
        match = self.build()
        self.assertEqual(match["piece_status"], "missing")
        self.assertEqual(match["official_scores"], self.match["scores"])
        team = match["teams"]["1"]
        self.assertEqual(team["coverage"]["samples"], 7)
        self.assertEqual(team["coverage"]["expected"], 1600)
        self.assertEqual(team["metrics"], dict(cycles=1, opponent_proximity=1, auto_m=3.2,
                                              endgame_m=.6, shots=None, passes=None, possessions=None))
        self.assertEqual({a["kind"] for a in team["actions"]},
                         {"auto_motion", "cycle", "opponent_proximity", "endgame_motion"})
        self.assertTrue(all(v is None for v in match["teams"]["3"]["metrics"].values()))
        self.publish([(0, 7.2), (1, 8), (2, 8.8), (4, 8), (5, 7.2)])
        self.assertIsNone(self.build()["teams"]["1"]["metrics"]["cycles"])

    def test_pass_then_shot(self):
        match = self.build(self.obs)
        a, b = [match["teams"][t] for t in ("1", "2")]
        self.assertEqual(a["metrics"]["passes"], 1)
        self.assertIsNone(b["metrics"]["passes"])
        self.assertEqual(a["metrics"]["possessions"], 1)
        self.assertEqual(a["coverage"]["piece_samples"], 11)
        event, = [e for e in a["actions"] if e["kind"] == "pass"]
        self.assertEqual(event, dict(kind="pass", piece="ball", receiver=2, release_tick=2,
                                     start_tick=0, tick=7, min_confidence=.92))
        self.assertEqual(b["metrics"]["shots"], 1)
        self.assertIsNone(a["metrics"]["shots"])
        self.assertEqual(match["pieces"], "pieces.json")

    def test_weak_discontinuous_or_ambiguous_evidence(self):
        for change in [dict(confidence=.79), dict(frame=10), dict(source="interpolated"),
                       dict(view="other"), dict(piece="different")]:
            obs = self.obs.copy()
            obs[4] = dict(obs[4], **change)
            self.assertIsNone(self.build(obs)["teams"]["1"]["metrics"]["passes"])
        self.assertIsNone(self.build(self.obs+[self.obs[1]])["teams"]["1"]["metrics"]["passes"])
        self.publish([(t, 1) for t in range(11)], ambiguous=True)
        self.assertIsNone(self.build(self.obs)["teams"]["1"]["metrics"]["possessions"])
        self.publish([(t, 1) for t in range(197, 208)])
        obs = [dict(p, tick=p["tick"]+197, frame=p["frame"]+197) for p in self.obs]
        self.assertIsNone(self.build(obs)["teams"]["1"]["metrics"]["passes"])

    def test_partial_failure_is_local(self):
        self.pieces.write_text("{")
        self.paths.with_name("bad").mkdir()
        (self.root / "bad/paths.json").write_text("[]")
        self.state["matches"] = [dict(self.match, report=None),
                                 dict(self.match, report="bad/index.html"), self.match]
        missing, broken, valid = actions.build(self.root, self.state)["matches"]
        for m in (missing, broken):
            self.assertIn("error", m)
            self.assertIsNone(m["teams"]["1"]["coverage"]["samples"])
        self.assertEqual(valid["piece_status"], "invalid")
        self.assertEqual(valid["teams"]["1"]["metrics"]["auto_m"], 0)
        self.assertIsNone(valid["teams"]["1"]["metrics"]["shots"])
