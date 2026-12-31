import unittest
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,report
from experiments.knowledge_core_unification.hkb.superposition import Memory,Page,values
from ..y225.walsh import WalshPlan
from .compact import CompactPlan

class CompactTests(unittest.TestCase):
    def test_exact_status_and_independent_fields(self):
        w=world(9883,24)
        for width in (256,512):
            m=Memory.acquire(w.body,('sense',),width=width,seed=9883)
            for page in m.pages:
                base=WalshPlan.compile(m,page);ref=page.unbind(m.seed)
                for mode in ('half','single','cg'):
                    p=CompactPlan.compile(m,page,mode);self.assertIsNotNone(p)
                    status,rows,method,n,e=p.recover_page(m);self.assertEqual(status,'recovered')
                    self.assertLess(p.nbytes(),base.nbytes())
                    for key,f in rows.items():
                        self.assertEqual([(i,l) for i,l,_ in f.rows],[(i,l) for i,l,_ in ref[key].rows])
                        np.testing.assert_allclose(values(f),values(ref[key]),atol=1e-10)
                        if key[5] in w.states:
                            for i,lev,q in f.rows:np.testing.assert_allclose(q,w.states[key[5]][i],atol=1e-10)
    def test_generation_and_factor_integrity(self):
        w=world(9887,4);m=Memory.acquire(w.body,('sense',),seed=9887);page=m.pages[0]
        plan=CompactPlan.compile(m,page,'half');self.assertEqual(plan.recover_page(m)[0],'recovered')
        self.assertEqual(replace(plan,factor=bytes(len(plan.factor))).recover_page(m)[0],'interference')
        bad=replace(m,pages=(Page(page.slots,bytes(len(page.signal))),));self.assertEqual(plan.recover_page(bad)[0],'interference')
        new={i:tuple(reversed(p)) for i,p in w.states['held-0'].items()}
        for g in ('red','blue'):w.body.write(report('obs-held-0',g,'held-0',new,1), expected_prior=0)
        self.assertEqual(plan.recover_page(m)[0],'stale')
        m2=m.refresh();status,rows,*_=plan.recover_page(m2);self.assertEqual(status,'recovered')
        key=next(k for k in rows if k[5]=='held-0')
        for i,lev,p in rows[key].rows:np.testing.assert_allclose(p,new[i],atol=1e-10)
    def test_bounded_fallback(self):
        from unittest.mock import patch
        w=world(9901,12);m=Memory.acquire(w.body,('sense',),seed=9901);page=m.pages[0]
        plan=CompactPlan.compile(m,page,'cg')
        with patch('experiments.knowledge_core_unification.yellow.y226.compact.MAX_CG',1):
            status,rows,method,n,_=plan.recover_page(m)
        self.assertEqual(method,'cg_fallback');self.assertEqual(status,'recovered');self.assertEqual(rows,page.unbind(m.seed))

if __name__=='__main__':unittest.main()
