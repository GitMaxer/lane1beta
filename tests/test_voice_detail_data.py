"""Structural checks for the detail data generators (stdlib only)."""

import unittest
from collections import Counter

from tools import voice_detail_data as data


class VoiceDetailDataTests(unittest.TestCase):
    def test_lessons_count_suffix_and_detail_targets(self):
        rows = list(data.lessons())
        self.assertEqual(len(rows), 40)
        self.assertTrue(all(prompt.endswith(" Give details.") for prompt, _ in rows))
        self.assertTrue(all(answer.endswith((" today.", " yesterday.")) for _, answer in rows))
        self.assertEqual(sum(" sent the " in answer for _, answer in rows), 20)

    def test_lesson_event_schedule_is_crossed(self):
        rows = list(data.lessons())
        events = rows[::2]
        self.assertEqual(len(events), 20)
        object_counts = Counter()
        object_time = Counter()
        object_voice = Counter()
        object_time_voice = Counter()
        times = Counter()
        voices = Counter()
        for prompt, _ in events:
            thing = next(word for word in data.OBJECTS if f"a {word}" in prompt)
            when = next(day for day in data.TIMES if prompt.startswith(day))
            voice = "passive" if " was sent " in prompt else "active"
            object_counts[thing] += 1
            object_time[thing, when] += 1
            object_voice[thing, voice] += 1
            object_time_voice[thing, when, voice] += 1
            times[when] += 1
            voices[voice] += 1
        self.assertEqual(set(object_counts.values()), {5})
        self.assertEqual(set(times.values()), {10})
        self.assertEqual(set(voices.values()), {10})
        self.assertTrue(all(object_time[o, t] >= 2 for o in data.OBJECTS for t in data.TIMES))
        self.assertTrue(all(2 <= object_time[o, t] <= 3
                            for o in data.OBJECTS for t in data.TIMES))
        self.assertTrue(all(2 <= object_voice[o, v] <= 3
                            for o in data.OBJECTS for v in ("active", "passive")))
        self.assertTrue(all(object_time_voice[o, t, v] >= 1
                            for o in data.OBJECTS for t in data.TIMES
                            for v in ("active", "passive")))

    def test_evaluation_partition_and_reverse_order(self):
        forward, reverse = list(data.evaluation())
        self.assertEqual(forward[0], "forward_0")
        self.assertEqual(reverse[0], "reverse_0")
        self.assertEqual(len(forward[1]), 32)
        self.assertEqual(reverse[1], forward[1][::-1])
        held = {frozenset((a, b)) for a, b, *_ in data.EVENTS}
        taught = {frozenset((data.NAMES[a], data.NAMES[b]))
                  for a, b in data.STUDY + data.EXTRA_EDGES}
        for prompt, _ in forward[1]:
            pair = next(edge for edge in held if all(name in prompt for name in edge))
            self.assertNotIn(pair, taught)

    def test_calibration_has_eight_input_pairs(self):
        pairs = data.calibration()
        self.assertEqual(len(pairs), 8)
        self.assertTrue(all(detail == plain + " Give details." for plain, detail in pairs))
        self.assertTrue(all("Who sent" in plain for plain, _ in pairs))


if __name__ == "__main__":
    unittest.main()
