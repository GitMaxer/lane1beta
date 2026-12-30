"""Mutation tests for the experiment's independent completion and pairing checks."""
import unittest

import audit
import cohort


def example():
    row = dict(prompt=cohort.held(4547, True, 0)[0].prompt, ids=[3619, audit.EOS],
               expected=[3619, audit.EOS], output="Jack", finish="learned_eos", ticks=5,
               sources=[dict(slot=("North", "Alice", "giver"), status="QUALIFIED",
                             span=[0, 48], trace="unique", resonance=1., row=0)])
    row["paths"] = [
        dict(pos=i, phase=i, broken=False, prefix=row["ids"][:i], mask=None, encoded="drive", physical="x", read="x",
             windows=[dict(ticks=[i+4], drive="drive", event=True, mesh=["m"], winners=1, spikes=1)],
             event=True, scores="s", winner=w, eos_margin=(-1., 1.)[i])
        for i, w in enumerate(row["ids"])]
    return row


class TestAudit(unittest.TestCase):
    def setUp(self):
        self.trial = cohort.held(4547, True, 0)[0]

    def test_exact_requires_actual_stop(self):
        row = example()
        audit.verify_answer(row, self.trial)
        self.assertTrue(audit.exact(row))
        row["finish"] = "token_budget"
        self.assertFalse(audit.exact(row))
        with self.assertRaises(ValueError):
            audit.verify_answer(row, self.trial)

    def test_absence_has_no_score(self):
        row = example()
        p = row["paths"][-1]
        p["windows"][0].update(event=False, winners=0)
        p.update(event=False, scores=None, winner=None, eos_margin=None)
        row.update(ids=[3619], finish="no_mesh_event")
        audit.verify_answer(row, self.trial)
        self.assertEqual(audit.aggregate([row])["unavailable"], 1)
        self.assertFalse(audit.exact(row))
        for key, value in (("scores", "s"), ("winner", audit.EOS), ("eos_margin", 1.)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                p[key] = value
                audit.verify_answer(row, self.trial)
            p[key] = None

    def test_reject_unauthorized_or_impossible_paths(self):
        for mutation in (lambda r: r["sources"][0].update(trace="revoked"),
                         lambda r: r["sources"][0].update(span=[2, 4]),
                         lambda r: r.update(output="Kate"),
                         lambda r: r["paths"][0].update(encoded="other"),
                         lambda r: r["paths"][0].update(read="other"),
                         lambda r: r["paths"][1].update(prefix=[7]),
                         lambda r: r["paths"][1]["windows"][0].update(ticks=[8]),
                         lambda r: r["paths"][0]["windows"][0].update(spikes=0),
                         lambda r: r["paths"][1].update(eos_margin=-1.),
                         lambda r: r["paths"][1].update(phase=0)):
            r = example()
            mutation(r)
            with self.assertRaises(ValueError):
                audit.verify_answer(r, self.trial)

    def test_joint_cannot_pool_separate_successes(self):
        short, long = example(), example()
        long["expected"] = [3619, 3619, audit.EOS]
        owners = [dict(speech=dict(final={"A0.2": r})) for r in (short, long)]
        self.assertEqual(audit.summarize(owners, "final")["pairs"], 0)
        long["ids"] = long["expected"]
        self.assertEqual(audit.summarize(owners, "final")["pairs"], 1)
        long["prompt"] = "different"
        with self.assertRaises(ValueError):
            audit.summarize(owners, "final")


if __name__ == "__main__":
    unittest.main()
