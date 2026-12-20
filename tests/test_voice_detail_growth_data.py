"""Lightweight structural checks for vocabulary growth data."""
import unittest
from collections import defaultdict

from tools import voice_detail_growth_data as data


class VoiceDetailGrowthTests(unittest.TestCase):
    def test_lessons_count_and_new_lexical_positions(self):
        rows = list(data.lessons())
        self.assertEqual(len(rows), 40)
        found = defaultdict(set)
        for i in range(0, len(rows), 2):
            self.assertIn("Who sent the ", rows[i][0])
            self.assertIn("Who received the ", rows[i + 1][0])
        for prompt, answer in rows:
            for item in data.NEW_OBJECTS:
                if f"a {item} " in prompt or f"a {item}." in prompt:
                    self.assertIn(f"the {item} ", answer)
                    self.assertTrue(prompt.endswith("the item? Give details."))
                    found[item].add("sent" if " sent the " in answer else "received")
        self.assertEqual(set(found), set(data.NEW_OBJECTS))
        self.assertTrue(all(found[item] == {"sent", "received"} for item in data.NEW_OBJECTS))
        for item in data.NEW_OBJECTS:
            prompts = [p for p, a in rows if f"the {item} " in a]
            self.assertEqual(len(prompts), 10)
            self.assertEqual(len({(p.split()[0], " was " in p) for p in prompts}), 4)
        self.assertEqual(len(set(p for p, _ in rows)), 40)
        self.assertFalse(set(p for p, _ in rows) & set(p for p, _ in next(data.evaluation())[1]))

    def test_evaluation_shape_and_reverse_order(self):
        (f, rows), (r, rev) = list(data.evaluation())
        self.assertEqual((f, r), ("forward_0", "reverse_0"))
        self.assertEqual(len(rows), 16)
        self.assertEqual(rev, rows[::-1])
        self.assertTrue(all("Give details." in p for p, _ in rows))
        self.assertTrue(all("Who sent the " in rows[i][0] and "Who received the " in rows[i+1][0]
                            for i in range(0, 16, 2)))


if __name__ == "__main__":
    unittest.main()
