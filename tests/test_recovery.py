import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

from synoptic import recovery as r, recheck
from synoptic.contract import point
from synoptic.fusion import fuse

MATCH = dict(match_key="test", field_m=[16, 8], alliances={"red": [1, 2, 3], "blue": [4, 5, 6]},
             video=dict(fps=60, frame_count=12000), clock=dict(start_frame=0, auto_end_frame=1200,
             teleop_frame=1440, auto_s=20, teleop_s=140))


def robot(frame, team=1, x=4, camera="main"):
    return point(MATCH, frame, str(team), team, "red", x, 3, "observed", (camera,), .9, .9)


def read(team, view="main"):
    return dict(team=team, camera=view, posterior=.995, quality=.94)


def merge(main, combined, donors, votes):
    jobs = r.targets(main, combined, donors, list(range(0, 1800, 6)), MATCH, 2.)
    return r.reconcile(main, combined, jobs, {key: votes.get(key, []) for key in jobs}, MATCH)


class TestRecovery(unittest.TestCase):
    def test_two_separate_frames_confirm_same_trajectory(self):
        main = [robot(0)]
        donors = [robot(f) for f in (300, 306, 312, 318, 366)]
        votes = {(f, 1): [read(1)] for f in (306, 312)}
        paths, audit = merge(main, main, donors, votes)
        self.assertEqual([p.frame for p in paths], [0, 306, 312, 318])
        self.assertEqual([f["robots"][0]["team"] for f in fuse({"v":list(map(asdict, paths))})], [1]*4)
        self.assertEqual(audit[-1]["decision"], "unconfirmed")
        del votes[306, 1]
        self.assertEqual(merge(main, main, donors, votes)[0], main)

    def test_long_loss_requires_distinct_read_frames_on_one_track(self):
        donors = [replace(robot(f), cameras=("main", "corner_left")) for f in (600, 606, 612)]
        votes = {(600, 1): [read(1), read(1, "corner_left")]}
        self.assertEqual(merge([], [], donors, votes)[0], [])
        votes[612, 1] = [read(1)]
        paths, _ = merge([], [], donors, votes)
        self.assertEqual([p.frame for p in paths], [600, 606, 612])
        for p in paths:
            self.assertEqual(p.identity_evidence["reads"], [600, 612])
            self.assertIsNone(p.identity_confidence)
        split = donors[:2] + [replace(donors[2], track="new")]
        self.assertEqual(merge([], [], split, votes)[0], [])
        votes[606, 1] = [read(2)]
        self.assertEqual(merge([], [], donors, votes)[0], [])

    def test_simultaneous_recoveries_withhold_only_colliding_boxes(self):
        donors = [robot(f, t, x) for f in (600, 606) for t, x in ((1, 4), (2, 4.5), (3, 8))]
        votes = {(p.frame, p.team): [read(p.team)] for p in donors}
        for order in (donors, donors[::-1]):
            paths, audit = merge([], [], order, votes)
            self.assertEqual([(p.frame, p.team) for p in paths], [(600, 3), (606, 3)])
            self.assertEqual([a["decision"] for a in audit], ["collision", "collision", "recover"]*2)

    def test_weak_reads_coasts_and_low_score_boxes_do_not_recover(self):
        donors = [replace(robot(600), source="coasting"), replace(robot(606), detector_confidence=.49)]
        self.assertEqual(merge([], [], donors, {}), ([], []))
        self.assertIsNone(r.verdict([dict(read(1), quality=.2)], [1,2,3]))
        self.assertIsNone(r.verdict([read(1), read(2, "corner_left")], [1,2,3]))
        with self.assertRaisesRegex(ValueError, "invalid bumper"):
            r.verdict([read(4)], [1,2,3])

    def test_transition_and_teleports_do_not_join(self):
        for frames in [(1194, 1440), (606, 612)]:
            donors = [robot(frames[0]), robot(frames[1], x=12 if frames[0]==606 else 4)]
            self.assertEqual(merge([], [], donors, {(f,1): [read(1)] for f in frames})[0], [])

    def test_crossing_swap_requires_reciprocal_repeat(self):
        main = [robot(f,t,x)for f in (60,66) for t,x in ((1,4), (2,5))]
        votes = {(p.frame,p.team):[read(3-p.team)] for p in main}
        paths, audit = merge(main, main, [], votes)
        self.assertEqual([p.team for p in paths],[2,1,2,1])
        rows = list(map(asdict, paths))
        self.assertEqual([r["team"] for f in fuse({"v":rows}) for r in f["robots"]], [2,1,2,1])
        rows[0]["identity_evidence"]["reciprocal_reads"] = [60]
        self.assertIsNone(next(fuse({"v":rows}))["robots"][0]["team"])
        self.assertEqual([p.x_m for p in paths],[p.x_m for p in main])
        del votes[60,2]
        self.assertEqual(merge(main, main, [], votes)[0], main)

    def test_handoff_restores_original_estimate(self):
        corner = robot(60, 2, 4.4, "corner_left")
        previous = replace(corner, source="interpolated", cameras=(), x_m=5.7)
        merged = [robot(30, 1, 4, "corner_left"), corner]
        paths, audit = merge([previous], merged, [], {(60,2):[read(1, "corner_left")]})
        self.assertEqual(paths, [previous])
        self.assertEqual(audit[-1]["reason"], "handoff")

    def test_conflict_never_duplicates_a_robot(self):
        main = [robot(f, 1)for f in (600,606)]
        donors = [robot(f, 2)for f in (600,606)]
        paths, audit = merge(main, main, donors, {(f,1):[read(2)]for f in (600,606)})
        self.assertEqual(paths, main)
        self.assertEqual([a["decision"] for a in audit], ["review","review"])

    def test_estimate_replacement_and_slot_limit(self):
        donors = [robot(f)for f in (600,606)]
        old = [replace(p, source="held", cameras=())for p in donors]
        votes = {(f,1):[read(1)] for f in (600,606)}
        paths, audit = merge(old, old, donors, votes)
        self.assertTrue(all(a["decision"]=="replace_estimate" for a in audit))
        self.assertTrue(all(p.source=="observed" for p in paths))
        other = [robot(f,t,x)for f in (600,606)for t,x in ((2,7),(3,10),(None,14))]
        self.assertEqual(len(merge(other,other,donors,votes)[0]),6)

    def test_reject_stale_rechecks_and_wrong_camera(self):
        with patch.object(r, "read", return_value={"inputs":{}}), patch.object(r, "inputs", return_value={"main":"new"}):
            with self.assertRaisesRegex(ValueError, "stale"):
                r.integrate(Path("."), MATCH, [], [], {}, {})
        with self.assertRaisesRegex(ValueError, "wrong recheck camera"):
            merge([],[],[robot(660)], {(660,1):[read(1,"corner_left")]})

    def test_two_similar_boxes_abstain(self):
        names = {0:"red_bumper",1:"blue_bumper"}
        red = (8,12,68,32,.9,0)
        self.assertEqual(recheck.select([red],names,"red",35,20), red[:4])
        self.assertIsNone(recheck.select([red,(14,12,74,33,.9,0)],names,"red",40,21))
        self.assertIsNone(recheck.select([red],names,"blue",35,20))


class TestRecoveryWorker(unittest.TestCase):
    def test_cache_and_fresh_parallax_are_separate_and_cache_updates_invalidate(self):
        import sqlite3
        import tempfile
        from synoptic import models, worker

        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        worker.setup(db)
        db.execute("CREATE TABLE workspace(id INTEGER, snapshot TEXT)")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "game.mp4"
            video.write_bytes(b"video")
            (root / "config.yaml").write_text("test")
            cache = root / "prior"
            (cache / "game").mkdir(parents=True)
            for name in ("result.json", "match.json"):
                (cache / "game" / name).write_text("{}")
            state = dict(matches=[dict(match_key="game", alliances={})],
                         inputs=[dict(status="queued", matches=["game"], path=str(video),
                                      sha256=models.sha256(video), fps=30)])
            def process(**opts):
                worker.process(db, root, state, (root, root), 60, cascade_root=root,
                               recovery=True, **opts)
            with self.assertRaisesRegex(ValueError, "requires --gap-only"):
                process()
            with patch("synoptic.worker.subprocess.run") as launch, \
                    patch("synoptic.worker.normalize", return_value={}) as normalize:
                process(gap_only=True)
                self.assertEqual([c.args[0][2] for c in launch.call_args_list],
                                 ["synoptic.crabbots", "synoptic.parallax",
                                  "synoptic.gap_detector", "synoptic.recheck"])
                self.assertIn("--export-clock", launch.call_args_list[0].args[0])
                self.assertFalse(normalize.call_args.args[0]["recovery_cached"])
                launch.reset_mock()
                for _ in range(2):
                    process(gap_only=True, recovery_cache=cache)
                self.assertEqual([c.args[0][2] for c in launch.call_args_list],
                                 ["synoptic.crabbots", "synoptic.gap_detector", "synoptic.recheck"])
                self.assertTrue(normalize.call_args.args[0]["recovery_cached"])
                self.assertNotIn("--export-clock", launch.call_args_list[0].args[0])
                (cache / "game/match.json").write_text('{"updated":1}')
                process(gap_only=True, recovery_cache=cache)
                self.assertEqual(launch.call_count, 6)
                self.assertEqual((normalize.call_args.args[1] / "parallax/match.json").read_text(),
                                 '{"updated":1}')
                self.assertNotIn("s4_crossings", normalize.call_args.args[0])
                for _ in range(2):
                    process(gap_only=True, recovery_cache=cache, s4_crossings=True)
                self.assertEqual(launch.call_count, 9)
                self.assertTrue(normalize.call_args.args[0]["s4_crossings"])
                with self.assertRaisesRegex(ValueError, "requires --recovery"):
                    worker.process(db, root, state, (root, root), 60, s4_crossings=True)
