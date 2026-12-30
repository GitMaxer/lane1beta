"""SYNARCH #114, shared parsing alternatives must not become independent."""
import unittest

import numpy as np

from experiments.knowledge_core_unification.hkb.alternatives import VERSION
from experiments.knowledge_core_unification.hkb.contract import (
    SPATIAL_EVENT, decode, encode,
)
from experiments.knowledge_core_unification.hkb.example import new_body, vertex, witness
from experiments.knowledge_core_unification.hkb.spatial_example import query


def fixture(pairs, dependence="unknown"):
    root = decode(query(0, 0))
    levels = root.pop("levels")
    root.pop("micro")
    root["version"] = VERSION
    root["alternatives"] = [
        dict(id=f"parse-{i}", mass=1/len(pairs), dependence=dependence,
             micro={"agent": x, "metaphor": z}, levels=levels)
        for i, (x, z) in enumerate(pairs)
    ]
    return root


def world(product=False):
    b = new_body()
    receipts = []
    for phase in ("fit", "validate"):
        for i in range(27):
            x, z = divmod(i % 9, 3)
            y = (x*z if product else x+z) % 3
            for g in ("a", "b"):
                raw = witness(f"{phase}-{i}-{g}", phase+g, event=f"{phase}-{i}",
                              version=SPATIAL_EVENT, partition=phase,
                              before={"agent": vertex(x), "metaphor": vertex(z)},
                              before_levels={"agent": 30, "metaphor": 12},
                              after={"goal": vertex(y)}, after_levels={"goal": 9})
                receipts.append(b.write(raw).receipt)
    return b, receipts


P, Q, MIX = vertex(0), vertex(1), [.5, .5, 0.]


class ParseTests(unittest.TestCase):
    def test_equal_marginals_three_distinct_answers(self):
        body, receipts = world()
        cases = [
            (fixture([(MIX, MIX)], "independent"), (.25, .5, .25)),
            (fixture([(P, P), (Q, Q)]), (.5, 0., .5)),
            (fixture([(P, Q), (Q, P)]), (0., 1., 0.)),
        ]
        for data, truth in cases:
            raw = encode(data)
            result = body.spatial_alternatives(raw)
            self.assertFalse(result.execution_permitted)
            row, = result.predictions
            np.testing.assert_allclose(row.weights, truth, atol=1e-7)
            self.assertTrue(all(b.read.evidence.status == "unknown" for b in result.branches))
            self.assertEqual(len(result.readout()), len(data["alternatives"]))
            self.assertTrue(all(len(v[0]) == 512 for _, _, v in result.readout()))
            self.assertTrue(body.alternatives_current(raw, result))
            data["alternatives"].reverse()
            self.assertTrue(body.alternatives_current(encode(data), result))
        body.revoke(receipts[0])
        self.assertFalse(body.alternatives_current(raw, result))

    def test_unknown_dependence_fail_closed_and_single_soft_ok(self):
        body, _ = world()
        result = body.spatial_alternatives(encode(fixture([(MIX, MIX)])))
        self.assertEqual((result.status, result.skipped), ("uncertain", (("unknown_dependence", 1),)))
        self.assertEqual(result.predictions, ())
        self.assertEqual(result.branches[0].read.predictions, ())
        self.assertEqual(len(result.readout()[0][2][0]), 256)
        single = body.spatial_alternatives(encode(fixture([(P, MIX)])))
        self.assertEqual(single.predictions[0].candidates, (0, 1))

    def test_table_also_mixes_complete_interpretations(self):
        body, _ = world(product=True)
        for data, truth in [
            (fixture([(MIX, MIX)], "independent"), (.75, .25, 0.)),
            (fixture([(P, P), (Q, Q)]), (.5, .5, 0.)),
            (fixture([(P, Q), (Q, P)]), (1., 0., 0.)),
        ]:
            row, = body.spatial_alternatives(encode(data)).predictions
            np.testing.assert_allclose(row.weights, truth, atol=1e-7)
        self.assertEqual(body.spatial_alternatives(encode(fixture([(MIX, MIX)]))).status,
                         "uncertain")

    def test_malformed_and_partially_observed(self):
        body, _ = world()
        for bad in (dict(id="parse-0"), dict(mass=.1), dict(dependence="assume"),
                    dict(goal=1), dict(mass=True)):
            data = fixture([(P, Q), (Q, P)])
            data["alternatives"][1].update(bad)
            with self.assertRaises(ValueError):
                body.spatial_alternatives(encode(data))
        for pairs in ([], [(Q, P)]*3):
            with self.assertRaises(ValueError):
                body.spatial_alternatives(encode(fixture(pairs)))
        for flag in (True, False):
            data = fixture([(P, Q), (Q, P)])
            data["uncertain"] = flag
            data["alternatives"][1].update(micro={}, levels={})
            read = body.spatial_alternatives(encode(data))
            self.assertEqual(read.status, "uncertain")
            self.assertEqual(read.predictions, ())
            if not flag:
                self.assertEqual(read.skipped, (("missing_alternative", 1),))
