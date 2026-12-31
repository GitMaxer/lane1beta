"""Independent compile-seal and address-binding regressions."""
import unittest
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,record
from experiments.knowledge_core_unification.hkb.superposition import Memory,values
from experiments.knowledge_core_unification.hkb.affine_capacity import AffineMemory
from .walsh import WalshPlan,layout_arrays,gram
from ..y226.compact import CompactPlan
from ..y227.exact_gram import GramPlan
from ..y238.affine import AffinePlan,batch
from ..y240.erasure_update import recover
from ..y242.interleave import Interleaver

class CompileSealTests(unittest.TestCase):
    def test_rehashed_swapped_walsh_binding_refuses(self):
        w=world(9491,4)
        for j,who in enumerate(sorted(w.states)):
            state={i:tuple(float(k==(j%3)) for k in range(3)) for i in (8,9,17,27)}
            record(w.body,"obs-"+who,who,state,1)
        m=Memory.acquire(w.body,("sense",),width=256);p,=m.pages
        plan=WalshPlan.compile(m,p)
        stock=p.unbind(m.seed)
        self.assertGreater(np.max(abs(values(stock[p.slots[0].key])-values(stock[p.slots[1].key]))),.9)
        s,idx,off=layout_arrays(p,m.seed)
        self.assertEqual(p.slots[0].mask,p.slots[1].mask)
        s[[0,1]]=s[[1,0]]
        G=gram(s,idx,off);L=np.linalg.cholesky(G)
        forged=replace(plan,signs=s.astype(np.int8).tobytes(),factor=L[np.tril_indices(len(idx))].astype("<f8").tobytes())
        self.assertFalse(forged.content_current())
        self.assertEqual(forged.recover_page(m)[0],"interference")
        with self.assertRaises(ValueError):replace(forged,digest=forged.fingerprint())
        # Stronger synthetic private rehash still fails actual-layout check.
        object.__setattr__(forged,'digest',forged.fingerprint())
        self.assertTrue(forged.content_current())
        self.assertEqual(forged.recover_page(m)[0],"interference")

    def test_all_plans_compile_only(self):
        w=world(9497,4);m=Memory.acquire(w.body,("sense",));p=m.pages[0]
        for plan in (WalshPlan.compile(m,p),CompactPlan.compile(m,p,'half'),GramPlan.compile(m,p,'triangle')):
            self.assertTrue(plan.content_current())
            clone=replace(plan)
            self.assertFalse(clone.content_current());self.assertEqual(clone.recover_page(m)[0],"interference")
            with self.assertRaises(ValueError):replace(plan,digest=plan.fingerprint())
        a=AffineMemory.acquire(w.body,("sense",),mode="balanced");block=a.blocks[0];plan=AffinePlan.compile(a,block)
        self.assertTrue(plan.content_current());clone=replace(plan);self.assertFalse(clone.content_current())
        self.assertIsNone(clone.decode(a,block))
        self.assertEqual(recover(a,block,clone,block.vector).method,'invalid_layout')
        out=batch(a,(clone,),(block.slots[0].key,))
        self.assertEqual(out.rows[0][0],'recovered');self.assertEqual(out.exact,1)
        with self.assertRaises(ValueError):replace(plan,digest=plan.fingerprint())

    def test_malformed_interleaver_refuses_before_array_write(self):
        for p in ((0,)*256,tuple(range(255))+(256,),tuple(range(255))+(True,),tuple(range(255))):
            with self.assertRaises(ValueError):Interleaver("0"*64,p)
        with self.assertRaises(ValueError):Interleaver("bad",tuple(range(256)))
