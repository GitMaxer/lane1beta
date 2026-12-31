import unittest
from dataclasses import replace
import numpy as np
from ..hkb.bound_world import world,record
from ..hkb.superposition import Memory,values
from .pageplan import PagePlan,rhs,synthesis

class PageTests(unittest.TestCase):
    def test_exact_rhs_and_recovery(self):
        for seed in (9791,9793,9803):
            for d,n in ((256,12),(512,24)):
                w=world(seed,n)
                m=Memory.acquire(w.body,("sense",),width=d,seed=seed)
                for page in m.pages:
                    x,s,i=rhs(page,seed)
                    np.testing.assert_allclose(x,page.design(seed).T@page.vector,atol=1e-10)
                    plan=PagePlan.compile(m,page.slots[0].key)
                    status,allrows=plan.recover_all(m,page.slots[0].key)
                    self.assertEqual(status,"recovered")
                    ref=page.unbind(seed)
                    for key,v in ref.items():
                        np.testing.assert_allclose(values(v),values(allrows[key]),atol=1e-10)
                    decoded=np.concatenate([values(allrows[slot.key]) for slot in page.slots])
                    np.testing.assert_allclose(synthesis(decoded,s,i),page.vector,atol=1e-10)

    def test_frozen_plan_reuse_and_stale_layout(self):
        w=world(9791,4);m=Memory.acquire(w.body,("sense",),seed=9791)
        p=m.pages[0];key=p.slots[0].key
        plan=PagePlan.compile(m,key)
        who=key[-2]
        changed={i:tuple(np.roll(v,1)) for i,v in w.states[who].items()}
        record(w.body,"obs-"+who,who,changed,1)
        self.assertEqual(plan.recover(m,key)[0],"stale")
        updated=m.refresh()
        self.assertEqual(plan,PagePlan.compile(updated,key))
        np.testing.assert_allclose(values(plan.recover(updated,key)[1]),values(updated.recover(key)[1]),atol=1e-10)
        corrupt=replace(plan,lower=bytes(len(plan.lower)))
        self.assertEqual(corrupt.recover(updated,key)[0],"invalid_plan")
        other=p.slots[-1].key[-2]
        w.body.revoke(w.receipts[other][0])
        self.assertEqual(plan.recover(updated.refresh(),key)[0],"stale_layout")

    def test_revision_during_solve_refuses_result(self):
        from unittest.mock import patch
        from . import pageplan
        w=world(9791,4);m=Memory.acquire(w.body,("sense",),seed=9791)
        key=m.pages[0].slots[0].key
        plan=PagePlan.compile(m,key)
        original=pageplan.solve
        who=key[-2]
        def intervened(l,b,solver):
            out=original(l,b,solver)
            record(w.body,"obs-"+who,who,w.states[who],1)
            return out
        with patch.object(pageplan,"solve",side_effect=intervened):
            self.assertEqual(plan.recover_all(m,key),("stale",None))

if __name__=="__main__":unittest.main()
