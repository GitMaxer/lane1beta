"""Structural checks for atomic identity growth data."""
import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from tools import voice_identity_data as data
from tools import voice_detail_growth_data as prior
from tools.voice_focus_bench import EVENTS
from tools.voice_partner_vocab import NAMES

class VoiceIdentityDataTests(unittest.TestCase):
    def test_lessons_balance_and_roles(self):
        rows = list(data.lessons())
        self.assertEqual(len(rows), 40)
        self.assertEqual(len({p for p, _ in rows}), 40)
        by_item = defaultdict(list)
        for prompt, answer in rows:
            self.assertTrue(prompt.endswith("the item? Give details."), prompt)
            self.assertNotRegex(prompt.split(". ", 1)[1], r"\b(?:ball|coat|bag|cup)\b")
            item = next((x for x in data.NEW_OBJECTS if f"the {x} " in answer), None)
            self.assertIsNotNone(item, answer)
            by_item[item].append((prompt, answer))
            self.assertEqual(sum(name in answer for name in NAMES), 2, answer)
            self.assertTrue(any(name in answer for name in NAMES), answer)
        for item, examples in by_item.items():
            self.assertEqual(len(examples), 10)
            self.assertEqual(Counter("sent" if " sent the " in a else "received" for _, a in examples),
                             {"sent": 5, "received": 5})
            # Surface scene crosses both days and active/passive voice.
            combos = Counter((p.split(" ", 1)[0], " was " in p) for p, _ in examples)
            self.assertEqual(set(combos), {("Today", False), ("Today", True),
                                             ("Yesterday", False), ("Yesterday", True)})

    def test_evaluation_is_matched_and_disjoint(self):
        (f, rows), (r, reverse) = list(data.evaluation())
        self.assertEqual((f, r), ("forward_0", "reverse_0"))
        self.assertEqual(len(rows), 24)
        self.assertEqual(reverse, rows[::-1])
        train_prompts = {p for p, _ in data.lessons()}
        old_eval = {p for _, batch in prior.evaluation() for p, _ in batch}
        self.assertFalse({p for p, _ in rows} & train_prompts)
        self.assertFalse({p for p, _ in rows} & old_eval)
        for i, (sender, receiver, _obj, when, inverse) in enumerate(EVENTS):
            group = rows[i * 6:(i + 1) * 6]
            expected_items = {data.NEW_OBJECTS[i], prior.NEW_OBJECTS[(i + 1) % 4],
                              prior.OLD_OBJECTS[(i + 2) % 4]}
            self.assertEqual(len({p for p, _ in group}), 6)
            self.assertEqual({(p.split(" ", 1)[0], " was " in p) for p, _ in group}, {(when, inverse)})
            for item in expected_items:
                pair = [(p, a) for p, a in group if item in p.split(". ",1)[0].split()]
                self.assertEqual(len(pair), 2)
                self.assertEqual({"sent" if "Who sent the" in p else "received" for p, _ in pair}, {"sent", "received"})
                for prompt, answer in pair:
                    exp_sender, exp_receiver = receiver, sender
                    expected = (f"{exp_sender} sent the {item} to {exp_receiver} {when.lower()}."
                                if "Who sent the" in prompt else
                                f"{exp_receiver} got the {item} from {exp_sender} {when.lower()}.")
                    self.assertEqual(answer, expected)
                    question = prompt.split(". ", 1)[1]
                    self.assertNotIn(sender, question)
                    self.assertNotIn(receiver, question)
                    self.assertNotIn(item, question)

    def test_gpt2_atomic_tokens(self):
        vocab = json.loads((Path(__file__).parents[1] / "data/gpt2/vocab.json").read_text(encoding="utf-8"))
        self.assertEqual(len(data.NEW_OBJECTS), 4)
        for item in data.NEW_OBJECTS:
            self.assertIn("Ġ" + item, vocab)

if __name__ == "__main__":
    unittest.main()

