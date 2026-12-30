"""Compiled read plans and full decoding must reject corrupted generation bytes."""
import unittest
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world
from experiments.knowledge_core_unification.hkb.contract import Query
from experiments.knowledge_core_unification.hkb.superposition import Memory, Page, address
from experiments.knowledge_core_unification.hkb.readplan import ReadPlan

class ContentIntegrityTests(unittest.TestCase):
    def test_orthogonal_residual_cannot_pass_compiled_plan(self):
        w=world(9413,4)
        m=Memory.acquire(w.body,("sense",))
        key=address(Query.parse(w.queries["held-0"]))
        plan=ReadPlan.compile(m,key)
        self.assertEqual(plan.recover(m,key)[0],"recovered")
        page=next(p for p in m.pages if any(s.key==key for s in p.slots))
        design=page.design(m.seed)
        n=np.random.default_rng(42).standard_normal(m.width)
        n-=design @ np.linalg.lstsq(design,n,rcond=1e-12)[0]
        self.assertGreater(np.linalg.norm(n),1)
        corrupt=Page(page.slots,(page.vector+n).astype("<f8").tobytes())
        changed=replace(m,pages=tuple(corrupt if p is page else p for p in m.pages))
        self.assertFalse(changed.content_current())
        self.assertEqual(changed.recover(key)[0],"interference")
        self.assertEqual(plan.recover(changed,key)[0],"interference")
