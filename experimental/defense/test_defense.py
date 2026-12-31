"""Made-up tracks, so no match data is needed. Run: python -m unittest discover -s experimental/defense"""
from pathlib import Path
import sys
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("NumPy not installed")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import core3
import ledger

N = 5 * 100                                        # 100 s


def scene(length, width):
    """Six robots driving small circles in their own places, far from each other."""
    turn = np.arange(N) / 5
    home = [(length - 2, 1.5), (length - 2, 4), (length - 2, 6.5), (2, 1.5), (2, 4), (2, 6.5)]
    x = np.array([a + .6 * np.cos(turn + i) for i, (a, _) in enumerate(home)])
    y = np.array([b + .6 * np.sin(turn + i) for i, (_, b) in enumerate(home)])
    return dict(t=turn, live=np.ones(N, bool), tele=np.ones(N, bool), arrow=np.ones((2, N)), use=np.ones((6, N), bool),
                x=x, y=y, hub=np.zeros((6, N), int), pas=np.zeros((6, N), int), L=np.zeros((0, 11)))


class Defense(unittest.TestCase):
    def test_nobody_defends(self):
        for year in (2025, 2026):
            game = core3.Game(year)
            kinds = core3.analyse(scene(*game.field), game, ledger.visits)
            for kind in ("press", "deny", "pin", "steal", "path"):
                self.assertFalse(kinds[kind].any(), (year, kind))

    def test_pressing_works_for_both_sides(self):
        for year in (2025, 2026):
            game = core3.Game(year)
            seconds = []
            for hunter, prey in ((0, 3), (3, 0)):
                g = scene(*game.field)
                g["x"][prey] += np.linspace(0, 1, N)
                w = slice(100, 200)                # red 0 stays at one robot's side for 20 s
                side = 1.1 if prey > 2 else -1.1
                g["x"][hunter, w], g["y"][hunter, w] = g["x"][prey, w] + side, g["y"][prey, w]
                kinds = core3.analyse(g, game, ledger.visits)
                self.assertTrue((kinds["press_t"][hunter, 120:180] == prey).mean() > .8, year)
                self.assertFalse(kinds["press"][[i for i in range(6) if i not in (hunter, prey)]].any())
                seconds.append(kinds["press"][hunter].sum() / 5)
            self.assertAlmostEqual(*seconds, delta=3)

    def test_pin_is_not_a_stopped_robot(self):
        game = core3.Game(2026)
        g = scene(*game.field)
        w = slice(100, 150)                        # 10 s, blue 3 held against its own wall
        g["x"][3, w], g["y"][3, w], g["x"][0, w], g["y"][0, w] = .45, 1.5, 1.5, 1.5
        kinds = core3.analyse(g, game, ledger.visits)
        self.assertGreater(kinds["pin"][0, w].mean(), .6)
        self.assertFalse(kinds["pin"][3].any())
        self.assertFalse(kinds["stop"][3, 110:140].any())

    def test_game_files(self):
        self.assertEqual(core3.Game(2024).main, [])  # a description only, see the README


if __name__ == "__main__":
    unittest.main()
