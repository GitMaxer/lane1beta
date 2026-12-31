import unittest
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,report
from experiments.knowledge_core_unification.hkb.superposition import Memory, Page, basis, values
from experiments.knowledge_core_unification.hkb.readplan import ReadPlan
from .walsh import butterfly,layout_arrays,gram,rhs_and_synthesis,WalshPlan

class WalshTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.w=world(9811,24)
    def test_exact_basis_and_cross_gram(self):
        for width in (256,512):
            v=np.random.default_rng(width).standard_normal(width)
            b=butterfly(v)/np.sqrt(width)
            idx=np.arange(256)*(width//256);idx+=np.arange(256)%2 if width==512 else 0
            np.testing.assert_allclose(b[idx],basis(width).T@v,atol=1e-13)
            np.testing.assert_allclose(butterfly(b)/np.sqrt(width),v,atol=1e-13)
            m=Memory.acquire(self.w.body,('sense',),width=width,seed=9811)
            for p in m.pages:
                signs,ix,off=layout_arrays(p,m.seed);A=p.design(m.seed)
                G=gram(signs,ix,off)
                np.testing.assert_allclose(G,A.T@A,atol=5e-14)
                rhs=rhs_and_synthesis(signs,ix,off,p.vector)
                np.testing.assert_allclose(rhs,A.T@p.vector,atol=1e-12)
                x=np.random.default_rng(width).standard_normal(len(ix))
                _,out=rhs_and_synthesis(signs,ix,off,p.vector,x)
                np.testing.assert_allclose(out,A@x,atol=1e-12)

    def test_all_actual_pages_and_independent_values(self):
        for width in (256,512):
            m=Memory.acquire(self.w.body,('sense',),width=width,seed=9811)
            for p in m.pages:
                plan=WalshPlan.compile(m,p);self.assertIsNotNone(plan)
                status,rows,method=plan.recover_page(m);self.assertEqual(status,'recovered')
                self.assertEqual(method,'walsh')
                exact=p.unbind(m.seed);self.assertEqual(set(rows),set(exact))
                for key,f in rows.items():
                    self.assertEqual([(i,l) for i,l,_ in f.rows],[(i,l) for i,l,_ in exact[key].rows])
                    np.testing.assert_allclose(values(f),values(exact[key]),atol=1e-10)
                    if key[5] in self.w.states:
                        for i,lev,q in f.rows:np.testing.assert_allclose(q,self.w.states[key[5]][i],atol=1e-10)

    def test_same_layout_revision_and_invalidations(self):
        w=world(9817,4);m=Memory.acquire(w.body,('sense',),seed=9817)
        p=m.pages[0];plan=WalshPlan.compile(m,p)
        self.assertEqual(plan.recover_page(m)[0],'recovered')
        self.assertEqual(replace(plan,factor=bytes(len(plan.factor))).recover_page(m)[0],'interference')
        bad=replace(m,pages=(Page(p.slots,bytes(len(p.signal))),)+m.pages[1:]);self.assertEqual(plan.recover_page(bad)[0],'interference')
        old=w.states['held-0'];new={i:tuple(reversed(q)) for i,q in old.items()}
        if new==old:new={i:(0,0,1) if q!=(0,0,1) else (1,0,0) for i,q in old.items()}
        for g in ('red','blue'):w.body.write(report('obs-held-0',g,'held-0',new,1), expected_prior=0)
        self.assertEqual(plan.recover_page(m)[0],'stale')
        current=m.refresh();status,rows,_=plan.recover_page(current);self.assertEqual(status,'recovered')
        target=next(k for k in rows if k[5]=='held-0')
        for i,lev,q in rows[target].rows:np.testing.assert_allclose(q,new[i],atol=1e-10)
        self.assertNotEqual(current.generation,m.generation)
        w.body.revoke(w.receipts['held-1'][0]);current=current.refresh()
        self.assertIn(plan.recover_page(current)[0],('stale_layout','missing'))

if __name__=='__main__':unittest.main()
