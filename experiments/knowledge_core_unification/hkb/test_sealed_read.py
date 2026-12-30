import unittest
from dataclasses import replace
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,record
from experiments.knowledge_core_unification.hkb.contract import Query
from experiments.knowledge_core_unification.hkb.readplan import ReadPlan
from experiments.knowledge_core_unification.hkb.sealed_read import SealedMemory
from experiments.knowledge_core_unification.hkb.superposition import Memory,Page,_directory,address

def corrupt(m,index):
    p=m.pages[index];a=p.design(m.seed)
    n=np.random.default_rng(42).standard_normal(m.width)
    n-=a@np.linalg.lstsq(a,n,rcond=1e-12)[0]
    assert np.linalg.norm(n)>1
    bad=Page(p.slots,(p.vector+n).astype("<f8").tobytes())
    return replace(m,pages=m.pages[:index]+(bad,)+m.pages[index+1:])

def rehash(m):
    h=sha256(_directory(m.owner,m.predicates,m.width,m.seed,m.pages))
    for p in m.pages:h.update(p.signal)
    return h.hexdigest()

class SealedReadTests(unittest.TestCase):
    def test_selected_and_unrelated_page_corruption(self):
        w=world(9413,25);m=Memory.acquire(w.body,("sense",))
        self.assertGreater(len(m.pages),1)
        key=m.pages[-1].slots[-1].key;plan=ReadPlan.compile(m,key);seal=SealedMemory(m)
        self.assertEqual(seal.recover(plan,key),plan.recover(m,key))
        self.assertEqual(seal.recover(replace(plan,dual=plan.dual[:-8]),key)[0],"interference")
        for i in (0,len(m.pages)-1):
            bad=corrupt(m,i)
            with self.assertRaises(ValueError):SealedMemory(bad)
            with self.assertRaises(ValueError):SealedMemory(replace(bad,generation=rehash(bad)))
        p=m.pages[-1];old=p.signal
        try:
            object.__setattr__(p,"signal",corrupt(m,len(m.pages)-1).pages[-1].signal)
            self.assertEqual(seal.recover(plan,key)[0],"interference")
        finally:object.__setattr__(p,"signal",old)
        self.assertEqual(seal.recover(plan,key),plan.recover(m,key))

    def test_reseal_revision_and_plan_reuse(self):
        w=world(9413,12);m=Memory.acquire(w.body,("sense",));key=address(Query.parse(w.queries["held-0"]))
        plan=ReadPlan.compile(m,key);seal=SealedMemory(m);old=seal.recover(plan,key)
        who=key[5];new={k:tuple(np.roll(p,1).tolist()) for k,p in w.states[who].items()}
        record(w.body,"obs-"+who,who,new,1)
        self.assertEqual(seal.recover(plan,key)[0],"stale")
        fresh=m.refresh();resealed=seal.reseal(fresh)
        self.assertEqual(resealed.recover(plan,key),plan.recover(fresh,key))
        self.assertEqual(resealed.recover(plan,key)[0],"recovered")
        self.assertNotEqual(resealed.recover(plan,key),old)

    def test_incremental_reseal_exact_reused_page(self):
        w=world(9413,192);m=Memory.acquire(w.body,("sense",))
        seal=SealedMemory(m);plans=[ReadPlan.compile(m,p.slots[0].key) for p in m.pages]
        who=plans[0].key[5];new={k:tuple(np.roll(p,1).tolist()) for k,p in w.states[who].items()}
        record(w.body,"obs-"+who,who,new,1)
        fresh=m.refresh();incremental=seal.reseal(fresh);full=SealedMemory(fresh)
        self.assertEqual(incremental.allocation()["reused_geometry"],len(fresh.pages)-1)
        self.assertGreater(len(fresh.pages),1)
        for plan in plans:
            self.assertEqual(incremental.recover(plan,plan.key),full.recover(plan,plan.key))
            self.assertEqual(incremental.recover(plan,plan.key),plan.recover(fresh,plan.key))
