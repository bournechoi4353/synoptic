import json
import sqlite3
from contextlib import closing
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from synoptic import cascade, crossings as c, fusion, models, recovery, worker
from synoptic.contract import point
from synoptic.recovery import targets

try:
    import numpy as np
except ImportError:
    np = None

MATCH = dict(field_m=[16,8], alliances={"red": [1, 2, 3]}, video=dict(fps=60, frame_count=12000),
             clock=dict(start_frame=0, auto_end_frame=1200, teleop_frame=1440, auto_s=20, teleop_s=140))


def robot(f, team, x, view="main"):
    return point(MATCH, f, team, team, "red", x, 3, "observed", (view,), .9, .96)


def refs(view):
    return [robot(f, t, 3*t, view) for f in (0, 30, 60) for t in (1, 2, 3)]


def sequence():
    path = [robot(f, 1 if f <= 240 else 2, 3, "corner_left")
            for f in (210, 216, 222, 228, 234, 240, 264, 270, 276, 282)]
    merged = refs("corner_left") + path
    main = []
    for p in path:
        for t in (1, 2):
            estimate = replace(robot(p.frame, t, 3*t), source="interpolated", cameras=())
            main.append(estimate)
            if t != p.team:
                merged.append(estimate)
    return main, merged


@unittest.skipUnless(np is not None, "S4 replay requires NumPy")
class SequenceTests(unittest.TestCase):
    def solve(self, main, merged, true_team, reads=None):
        jobs = targets(main, merged, [], [], MATCH, 2)
        vectors = {k: np.eye(3)[true_team(p)-1] for k, p in c.observed(merged).items()}
        return c.resolve(main, merged, jobs, {k:(reads or {}).get(k, []) for k in jobs}, MATCH, vectors)

    def test_reassign_whole_handoff_without_digits(self):
        main, merged = sequence()
        paths, audit, windows = self.solve(main, merged, lambda p: 1 if p.frame >= 210 else p.team)
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0]["lanes"][0]["frames"], 10)
        self.assertEqual(sum(r["decision"] == "sequence_reassign" for r in audit), 4)
        self.assertEqual({p.team for p in paths if p.source == "observed" and p.frame >= 210}, {1})
        self.assertEqual([p for p in paths if p.frame == 282 and p.team == 2], [main[-1]])
        self.assertEqual(len(paths), len(merged))

    def test_qm7_handoff_without_target_slot_withholds_only_disputed_segment(self):
        # QM7 geometry, with 11318 and 9023 mapped to 1 and 2 and synthetic S4 features.
        def corner(f, team, x, y):
            return replace(robot(f, team, x, "corner_left"), y_m=y)

        main = [replace(robot(2200, 1, 4.93), y_m=7.50)]
        gallery = [robot(f, t, 3*t, "corner_left") for f in (1800, 1830) for t in (1, 2)]
        before = corner(2158, 1, 3.97, 7.90)
        disputed = [corner(2170, 1, 3.62, 5.69), corner(2176, 1, 3.52, 5.81),
                    corner(2182, 1, 3.46, 5.90)]
        after = [corner(f, 2, 3.43, 5.94) for f in (2206, 2212, 2218, 2224)]
        merged = gallery + [before] + disputed + main + after
        paths, audit, _ = self.solve(main, merged, lambda p: 2 if p in disputed else p.team)
        self.assertEqual(paths, gallery + [before] + main + after)
        self.assertEqual([(a["frame"], a["corroborated"]) for a in audit
                          if a["decision"] == "withhold_corner"], [(2170, 2), (2176, 2), (2182, 2)])

    def test_conflicting_strong_read_blocks_sequence_but_weak_does_not(self):
        main, merged = sequence()
        for quality, count in [(.95, 0), (.3, 4)]:
            _, audit, _ = self.solve(main, merged, lambda p: 1 if p.frame >= 210 else p.team,
                {(264, 2): [dict(team=2, camera="corner_left", quality=quality, posterior=.999)]})
            self.assertEqual(sum(r["decision"] == "sequence_reassign" for r in audit), count)

    def test_handoff_from_source_frames_to_paths(self):
        main, merged = sequence()
        jobs = targets(main, merged, [], [], MATCH, 2)
        vectors = {k: np.eye(3)[0 if p.frame >= 210 else p.team-1]
                   for k, p in c.observed(merged).items()}
        match = dict(MATCH, match_key="test")
        result = dict(sha256="source", field_m=match["field_m"], seconds=1, peak_allocated_bytes=0)
        request = dict(gap_only=True, recovery=True, s4_crossings=True, min_gap_s=2)
        gap_info = dict(seconds=1, parallax_seconds=0, peak_allocated_bytes=0)
        with tempfile.TemporaryDirectory() as tmp, closing(sqlite3.connect(":memory:")) as db:
            root = Path(tmp)
            db.row_factory = sqlite3.Row
            worker.setup(db)
            (root / "parallax").mkdir()
            (root / "parallax/result.json").write_text(json.dumps(result))
            for name in ("result.json", "tracks.parquet", "gap_detections.json", "parallax/match.json"):
                (root / name).write_bytes(b"fixture")
            data = dict(inputs=recovery.inputs(root, root/"parallax"), stages={}, appearance={},
                        seconds=0, metrics={}, peak_allocated_bytes=0,
                        rows=[dict(frame=f, team=t, reads=[]) for f,t in jobs])
            (root / "rechecks.json").write_text(json.dumps(data))
            with patch.object(fusion, "load_main", return_value=(result, match, main)), \
                    patch("synoptic.gap_detector.integrate", return_value=(merged, gap_info)), \
                    patch.object(recovery, "plan", return_value=jobs), patch.object(c, "bank", return_value=vectors):
                details = fusion.normalize(request, root)
            match["analyses"] = {"source": dict(details, status="complete", run=".")}
            worker.publish_match(db, root, match)
            report = json.loads((root / match["report"]).with_name("paths.json").read_bytes())
            restored = [r for frame in report["frames"] for r in frame["robots"]
                        if r["evidence"][0]["frame"] >= 264]
            self.assertEqual([r["team"] for r in restored], [1]*4)
            for r in restored:
                evidence, = r["evidence"]
                self.assertTrue(evidence["voted"])
                self.assertIsNone(evidence["identity_confidence"])
                self.assertEqual(evidence["identity_evidence"]["source_track"], "2")
                self.assertEqual(evidence["identity_evidence"]["frames"], [264,270,276,282])
            row = next(p for p in json.loads((root/"observations.json").read_bytes()) if p["frame"] == 264)
            for change in (dict(frames=[264]*3), dict(previous_similarity=None),
                           dict(previous_similarity=.99), dict(team=2), dict(decision="review")):
                bad = dict(row, identity_evidence=dict(row["identity_evidence"], **change))
                self.assertIsNone(next(fusion.fuse({"x":[bad]}))["robots"][0]["team"])
            other = dict(row, identity_evidence=None, identity_confidence=.99)
            for conflict in (dict(other, team=2), dict(other, x_m=9)):
                robots = next(fusion.fuse({"x":[row], "y":[conflict]}))["robots"]
                self.assertTrue(all(r["team"] is None for r in robots))

    def test_main_swaps_require_two_sustained_reciprocal_appearances(self):
        main = refs("main") + [robot(f, t, 3+t) for f in range(210, 246, 6) for t in (1, 2)]
        for both in (True, False):
            paths, audit, _ = self.solve(main, main, lambda p: 3-p.team if
                                         p.frame >= 210 and (both or p.team == 2) else p.team)
            self.assertEqual(sum(r["decision"] == "sequence_swap" for r in audit), 12 if both else 0)
            self.assertEqual([(p.track, p.x_m) for p in main], [(p.track, p.x_m) for p in paths])

    def test_two_short_crossings_cannot_pool_support_across_long_occlusion(self):
        # Both encounters share a context window, but only a short break can join lanes.
        for gap, swaps in ((30, 8), (36, 0)):
            with self.subTest(gap=gap):
                frames = (210, 216, 216 + gap, 222 + gap)
                main = refs("main") + [robot(f, t, 3+t) for f in frames for t in (1, 2)]
                paths, audit, windows = self.solve(main, main,
                    lambda p: 3-p.team if p.frame >= 210 else p.team)
                self.assertEqual(len(windows), 1)
                self.assertEqual(sum(a["decision"] == "sequence_swap" for a in audit), swaps)
                if swaps:
                    for p in paths[-swaps:]:
                        self.assertEqual(p.identity_evidence["frames"], list(frames))
                else:
                    self.assertEqual(paths, main)

    def test_third_lane_claiming_same_team_blocks_both_sides_of_swap(self):
        main = refs("main") + [robot(f, t, 3+t) for f in (210, 216, 222) for t in (1, 2, 3)]
        paths, audit, windows = self.solve(main, main,
            lambda p: {1: 2, 2: 1, 3: 1}[p.team] if p.frame >= 210 else p.team)
        lanes = windows[0]["lanes"]
        self.assertCountEqual([lane["winner"] for lane in lanes if lane["confirmed"]], [2, 1, 1])
        self.assertEqual([a["decision"] for a in audit], ["review"]*9)
        self.assertEqual(paths, main)

    def test_indistinguishable_appearance_never_swaps_even_with_digits(self):
        main = refs("main") + [robot(f, t, 3+t) for f in range(210, 246, 6) for t in (1, 2)]
        reads = {c.key(p): [dict(team=3-p.team, camera="main", quality=.99, posterior=.999)]
                 for p in main if p.frame >= 210}
        paths, _, _ = self.solve(main, main, lambda p: 1, reads)
        self.assertEqual(paths, main)

    def test_supporting_read_can_resolve_a_close_appearance_margin(self):
        lane = [robot(f, 1, 3) for f in (210, 216, 222)]
        gallery = refs("main")
        vectors = {c.key(p): np.array([1., 0.]) for p in lane}
        for p in gallery:
            cosine = {1: .85, 2: .77, 3: .1}[p.team]
            vectors[c.key(p)] = np.array([cosine, (1.-cosine**2)**.5])
        samples = c._references(gallery, {}, vectors, 60)
        for votes, expected in [({}, False), ({(216, 1): 1}, True), ({(216, 1): 2}, False)]:
            _, result = c._score(lane, [1, 2, 3], samples, vectors, votes, 60)
            self.assertEqual(result["confirmed"], expected)

    def test_missing_features_never_override_main_tracks(self):
        main = [robot(f, t, 3+t) for f in (210, 216, 222) for t in (1, 2)]
        jobs = targets(main, main, [], [], MATCH, 2)
        paths, _, windows = c.resolve(main, main, jobs, {k: [] for k in jobs}, MATCH, {})
        self.assertEqual(paths, main)
        self.assertEqual(windows[0]["lanes"], [])

    def test_cross_camera_and_phase_breaks_split_paths(self):
        rows = [robot(1194, 1, 3), robot(1440, 1, 3), robot(1446, 1, 3, "corner_left")]
        vectors = {c.key(p):np.ones(1) for p in rows}
        self.assertEqual(len(c._paths(rows, vectors, 60)), 3)
        jobs = {c.key(p): (p, "dispute") for p in rows}
        self.assertEqual(len(list(c.episodes(jobs, c.observed(rows), 60))), 2)

    def test_reject_stale_and_invalid_vectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            path = out / "crossings.npz"
            np.savez(path, keys=np.array([[6, 1]]), vectors=np.zeros((1, 128)))
            meta = dict(sha256=models.sha256(path), model=models.PARALLAX[cascade.S4], count=1)
            with self.assertRaisesRegex(ValueError, "invalid S4"):
                c.bank(out, meta, [robot(6, 1, 3)])
            path.write_bytes(b"stale")
            with self.assertRaisesRegex(ValueError, "stale"):
                c.bank(out, meta, [])
