import unittest
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.hkb.affine_capacity import AffineMemory
from experiments.knowledge_core_unification.hkb.bound_world import world
from experiments.knowledge_core_unification.hkb.erasure import restore
from experiments.knowledge_core_unification.hkb.superposition import values
from .packing import choose,materialize

class PackingTests(unittest.TestCase):
    def test_exact_layout_only_materialization(self):
        w=world(11311,48);m=AffineMemory.acquire(w.body,('sense',),mode='dense');slots=tuple(s for b in m.blocks for s in b.slots)
        for frac in (.25,.375,.5):
            p=choose(slots,m.width,m.seed,frac,cal_seed=7);self.assertFalse(p.unsupported);self.assertEqual(tuple(s for g in p.groups for s in g),slots);self.assertLessEqual(p.max_condition,24)
            with self.assertRaises(ValueError):materialize(m,replace(p,groups=p.groups+(p.groups[0],)))
            blocks=materialize(m,p)
            for block in blocks:
                rows=block.decode(m.seed);self.assertIsNotNone(rows)
                for key,f in rows.items():np.testing.assert_allclose(values(f),values(m.recover(key)[1]),atol=1e-10)
        w.body.revoke(w.receipts['held-0'][0])
        with self.assertRaises(ValueError):materialize(m,p)

if __name__=='__main__':unittest.main()
