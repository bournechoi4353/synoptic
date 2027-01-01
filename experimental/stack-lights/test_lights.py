import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from lights import MIDDLE, SIZE, Cuts, read

FPS, START, END = 10, 8, 172.5
NAMES = ["blue3", "blue2", "blue1", "red1"]


def video():
    """Four lights of a match: on, link lost from 60 s, E-stop from 100 s, and one that is never lit."""
    rng = np.random.default_rng(0)
    frames = rng.integers(40, 60, (int(180 * FPS), len(NAMES), SIZE, SIZE, 3), np.uint8)
    frames += rng.integers(0, 15, (len(frames), 1, 1, 1, 1), np.uint8)      # a cut that never changes is a graphic
    t = np.arange(len(frames)) / FPS
    playing = (t >= START) & (t < END)
    lost = playing & (t >= 60) & (t.astype(int) % 2 == 1)
    stopped = playing & (t >= 100)
    lamp = np.s_[MIDDLE - 4:MIDDLE + 5, MIDDLE - 4:MIDDLE + 5]
    amber = np.s_[MIDDLE + 5:MIDDLE + 12, MIDDLE - 4:MIDDLE + 5]
    for light, lit in enumerate((playing, playing & ~lost, playing & ~stopped)):
        for frame in np.flatnonzero(lit):
            frames[frame, light][lamp] = 250
    for frame in np.flatnonzero(stopped):
        frames[frame, 2][amber] = 20, 200, 240
    return Cuts(frames, NAMES, FPS)


class Reader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = read(video(), START + 1, hidden=["red1"])

    def state(self, name, t):
        return self.result["lights"][name]["state"][int((t - self.result["start"]) / .5)]

    def test_finds_start_and_end(self):
        self.assertAlmostEqual(self.result["start"], START, delta=.3)
        self.assertAlmostEqual(self.result["end"], END, delta=.3)

    def test_states(self):
        self.assertEqual(set(self.result["lights"]["blue3"]["state"]), {"#"})
        self.assertEqual([self.state("blue2", t) for t in (30, 90, 150)], ["#", "B", "B"])
        self.assertEqual([self.state("blue1", t) for t in (30, 90, 110, 160)], ["#", "#", "E", "E"])

    def test_hidden_light_is_not_read(self):
        self.assertEqual(set(self.result["lights"]["red1"]["state"]), {"?"})
        self.assertEqual(self.result["lights"]["red1"]["why"], "hidden")

    def test_no_match_in_the_video(self):
        still = Cuts(np.full((1800, 2, SIZE, SIZE, 3), 50, np.uint8), NAMES[:2], FPS)
        self.assertEqual(read(still, START)["lights"], {})


if __name__ == "__main__":
    unittest.main()
