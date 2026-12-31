import unittest
from itertools import product
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import FACETS,PATHS,target,report
from experiments.knowledge_core_unification.hkb.contract import LABELS,encode,decode
from experiments.knowledge_core_unification.purple_vsa2_joint_trajectory_p101.test_joint_trajectory import P,Q,MIX
from ..y261.multifacet import envelope,read_bounds
from ..y261.test_multifacet import fixture,packet
from .rectangle import rectangle,read_rectangles

def mask_event(masks,negate):
    return tuple(bool(all(mask&(1<<x) for mask,x in zip(masks,s,strict=True)))!=negate for s in product(range(3),repeat=len(masks)))

class RectangleTests(unittest.TestCase):
    def test_exact_lp_and_high_arity(self):
        rng=np.random.default_rng(21471)
        for n in (3,4):
            for i in range(24):
                p=tuple(rng.dirichlet(np.ones(3)) for _ in range(n));m=tuple(map(int,rng.integers(0,8,n)));F=(0,1) if i%2 else ();negate=bool(i%3)
                a=rectangle(p,m,F,negate);b=envelope(p,mask_event(m,negate),F)
                np.testing.assert_allclose(a,b[:2],atol=1e-10,rtol=0.)
        p=(MIX,)*64;m=(1,)*64
        np.testing.assert_allclose(rectangle(p,m),(0.,.5),atol=1e-15)
        np.testing.assert_allclose(rectangle(p,m,tuple(range(64))),(2.**-64,)*2,atol=1e-25)
    def test_actual_eight_facets(self):
        w,c,v,p,maps,_=fixture(21473);axes=FACETS
        for g in ('red','blue'):
            c.revise((report('obs-held-0',g,'held-0',{k:MIX for k in axes},3),),expected_digest=c.digest())
        path=PATHS[0];q=w.queries['held-0'];gen=c.digest()
        for n in (3,4,8):
            aa=axes[:n];labels=tuple(LABELS[k] for k in target(dict(zip(aa,(MIX,)*n)),path,maps))
            raw=packet(q,aa,((MIX,)*n,));requests=(((1,)*n,False),((7,)*n,False),((1,)*n,True))
            a=read_rectangles(c,raw,v,p,path,labels,requests,width=512,seed=21473)
            self.assertEqual(a.status,'bounded_inferred_candidate');self.assertFalse(a.execution_permitted)
            if n<=4:
                b=read_bounds(c,raw,v,p,path,labels,tuple(mask_event(*r) for r in requests),width=512,seed=21473)
                np.testing.assert_allclose(a.results,b.intervals,atol=1e-10,rtol=0.)
            np.testing.assert_allclose(a.results[1],(1.,1.),atol=1e-12)
        self.assertEqual(c.digest(),gen)
        for g in ('red','blue'):
            c.revise((report('obs-held-0',g,'held-0',{k:P for k in axes},4),),expected_digest=c.digest())
        raw=packet(q,axes,((P,)*8,(Q,)*8));labels=tuple(LABELS[k] for k in target(dict(zip(axes,(P,)*8)),path,maps))
        self.assertEqual(read_rectangles(c,raw,v,p,path,labels,(((7,)*8,False),)).status,'alternative_refused')
if __name__=='__main__':unittest.main()
