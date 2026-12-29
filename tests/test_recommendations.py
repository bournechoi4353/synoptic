import json
from pathlib import Path
import tempfile
import unittest

from synoptic import actions, recommendations, strategy


class RecommendationsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        data = dict(views={"a": dict(clock=dict(auto_s=20, teleop_s=140), field_m=[16, 8])},
                    frames=[dict(tick=t, robots=[dict(team=team, x_m=x, y_m=team, evidence=[])
                                                 for team in (1, 2)])
                            for t, x in enumerate([7.2, 8, 8.8, 9, 9])])
        (root / "paths.json").write_text(json.dumps(data))
        first = dict(match_key="2026abc_qm1", report="replay.html", cached=True,
                     alliances=dict(red=[1, 2, 3], blue=[4, 5, None]), scores=dict(red=91, blue=0))
        second = dict(first, match_key="2026abc_qm2", cached=False)
        third = dict(second, match_key="2026abc_qm3", report=None,
                     alliances=dict(red=[1, 4, None], blue=[2, 3, 5]))
        self.state = dict(matches=[first, second, third], event_key="2026abc",
                          teams={str(t): [1, 2, 3] for t in range(1, 6)})
        self.strategy = strategy.build(root, self.state)
        measured = self.strategy["briefings"][0]["measured"]
        measured["1"]["auto"]["crossings"][0]["clip"] = "clips/a.mp4"
        self.actions = dict(event="2026abc", matches=[])
        for match in (second, first):
            teams = {team: dict(alliance="red", coverage=dict(samples=5, expected=1600,
                                                              piece_samples=3),
                                actions=[dict(kind=kind, start_tick=1, tick=3, min_confidence=.85)])
                     for team, kind in (("1", "pass"), ("2", "shot"))}
            self.actions["matches"].append(dict(match_key=match["match_key"],
                                                replay=match["report"], teams=teams))

    def build(self):
        result = recommendations.build(self.state, self.actions, self.strategy)
        return json.loads(json.dumps(result, allow_nan=False))

    def test_schedule_order_roles_and_sides(self):
        report = self.build()
        a, b, c = report["briefings"]
        self.assertEqual(len(a["teams"]), 6)
        self.assertIsNone(a["recommendations"])
        self.assertIsNone(a["teams"][0]["role_fit"])
        self.assertEqual(b["teams"][0]["role_fit"]["pass"]["support"], "single match")
        pair, = b["recommendations"]
        self.assertEqual((pair["passer"], pair["shooter"], pair["alliance"]), (1, 2, "red"))
        self.assertTrue(all(e["cached"] for e in pair["evidence"]))
        self.assertIsNone(c["recommendations"])  # now opponents
        self.assertEqual(len(report["candidates"]), 5)
        self.assertEqual(report["candidates"][1]["role_fit"]["shot"]["support"], "repeated")
        self.assertIsNone(report["candidates"][2]["role_fit"])
        self.assertIsNone(report["ranking"])
        self.assertIsNone(report["predictions"])
        self.assertEqual(len(report["recommendations"]), 1)
        html = recommendations.page(report)
        for text in ("Consider 1 passing to 2", "cached", "replay.html#1", "0.85",
                     "5/1600", "clips/a.mp4", "Separate autonomous lanes", "Unassigned"):
            self.assertIn(text, html)

    def test_gaps_invalidated_evidence_and_no_self_pairing(self):
        second, first = self.actions["matches"]
        first["replay"] = "old.html"
        second["teams"]["1"]["actions"].append(second["teams"]["2"]["actions"][0])
        second["teams"]["2"]["coverage"]["samples"] = 0
        report = self.build()
        self.assertIsNone(report["recommendations"])
        self.assertEqual(report["candidates"][0]["measured_matches"], 1)
        self.assertIsNone(report["candidates"][1]["role_fit"])
        second["teams"]["1"]["alliance"] = "blue"
        self.assertTrue(all(c["role_fit"] is None for c in self.build()["candidates"]))
        self.actions["matches"].clear()
        self.assertIn("fit unknown", recommendations.page(self.build()))

    def test_mixed_event_rejected(self):
        self.actions["event"] = "2026other"
        with self.assertRaises(ValueError):
            self.build()

    def test_machine_stream_to_partner_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.state["matches"][1]["report"] = None
            key = self.state["matches"][0]["match_key"]
            view = dict(clock=dict(auto_s=20, teleop_s=140), field_m=[16, 8])
            paths = dict(match_key=key, views={"a": view}, frames=[])
            pieces = dict(match_key=key, version=1, observations=[])
            for tick, x in enumerate([1, 1, 1, 2, 3, 4, 4, 4, 5, 6, 7]):
                source = dict(view="a", frame=tick)
                robots = [dict(team=t, alliance="red", x_m=pos, y_m=1, evidence=[source])
                          for t, pos in ((1, 1), (2, 4))]
                paths["frames"].append(dict(tick=tick, robots=robots))
                state = "hub" if x == 7 else "carried" if x in (1, 4) else "flight"
                pieces["observations"].append(dict(source, piece="<A>", tick=tick, x_m=x, y_m=1,
                                                   confidence=.9, source="observed", state=state))
            (root / "paths.json").write_text(json.dumps(paths))
            (root / "pieces.json").write_text(json.dumps(pieces))
            self.strategy = strategy.build(root, self.state)
            self.actions = actions.build(root, self.state)
            report = self.build()
            pair, = report["recommendations"]
            self.assertEqual(pair["evidence"][0]["receiver"], 2)
            self.assertIn("piece &lt;A&gt;", recommendations.page(report))
            self.actions["matches"][0]["error"] = "Invalid replay evidence"
            self.assertIsNone(self.build()["recommendations"])
            (root / "pieces.json").unlink()
            self.actions = actions.build(root, self.state)
            report = self.build()
            self.assertIsNone(report["recommendations"])
            self.assertIn("unknown piece samples", recommendations.page(report))
