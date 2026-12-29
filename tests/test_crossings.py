import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from synoptic import cascade, crossings as c, models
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

    def test_conflicting_strong_read_blocks_sequence_but_weak_does_not(self):
        main, merged = sequence()
        for quality, count in [(.95, 0), (.3, 4)]:
            _, audit, _ = self.solve(main, merged, lambda p: 1 if p.frame >= 210 else p.team,
                {(264, 2): [dict(team=2, camera="corner_left", quality=quality, posterior=.999)]})
            self.assertEqual(sum(r["decision"] == "sequence_reassign" for r in audit), count)

    def test_main_swaps_require_two_sustained_reciprocal_appearances(self):
        main = refs("main") + [robot(f, t, 3+t) for f in range(210, 246, 6) for t in (1, 2)]
        for both in (True, False):
            paths, audit, _ = self.solve(main, main, lambda p: 3-p.team if
                                         p.frame >= 210 and (both or p.team == 2) else p.team)
            self.assertEqual(sum(r["decision"] == "sequence_swap" for r in audit), 12 if both else 0)
            self.assertEqual([(p.track, p.x_m) for p in main], [(p.track, p.x_m) for p in paths])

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
