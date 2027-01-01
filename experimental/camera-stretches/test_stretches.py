import sys
import unittest
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[2])]

from stretches import find_parts


class FindParts(unittest.TestCase):
    def parts(self, places):
        found = find_parts(enumerate(places), lambda a, b: abs(a - b) < .5)
        return [(p["start"], p["end"]) for p in found]

    def test_still_picture_is_one_part(self):
        self.assertEqual(self.parts([0] * 10), [(0, 9)])

    def test_new_place_starts_a_part_at_its_first_moment(self):
        self.assertEqual(self.parts([0] * 6 + [3] * 6), [(0, 5), (6, 11)])

    def test_one_odd_or_unreadable_moment_changes_nothing(self):
        self.assertEqual(self.parts([0, 0, 0, 7, 0, None, 0, 0]), [(0, 7)])

    def test_moving_picture_belongs_to_no_part(self):
        self.assertEqual(self.parts([0] * 5 + [1, 2, 3, 4] + [5] * 5), [(0, 4), (9, 13)])

    def test_short_parts_are_dropped(self):
        self.assertEqual(self.parts([0] * 6 + [3, 3] + [6] * 6), [(0, 5), (8, 13)])


if __name__ == "__main__":
    unittest.main()
