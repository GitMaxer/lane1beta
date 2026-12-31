import unittest
from itertools import combinations
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import FACETS,PATHS,target,report
from experiments.knowledge_core_unification.hkb.contract import LABELS
from experiments.knowledge_core_unification.purple_vsa2_joint_trajectory_p101.test_joint_trajectory import P,Q,MIX
from ..y261.test_multifacet import fixture,packet
from ..y264.test_forest import oracle
from .junction import interval,read_junction

class JunctionTests(unittest.TestCase):
    def test_triangle_and_width_refusal(self):
        diff=tuple(float(i!=j) for i in range(3) for j in range(3))
        r=interval((MIX,)*3,((0,1,diff),(0,2,diff),(1,2,diff)))
        self.assertTrue(r.exact);self.assertEqual(r.mode,'junction_exact')
        np.testing.assert_allclose(r.interval,(0.,2.),atol=1e-10)
        r=interval((MIX,)*5,tuple((i,j,diff) for i,j in combinations(range(5),2)))
        self.assertFalse(r.exact);self.assertEqual(r.mode,'width_relaxation')
    def test_random_cycle_and_partial(self):
        rng=np.random.default_rng(21541)
        for n in (3,4):
            for i in range(8):
                p=tuple(rng.dirichlet(np.ones(3)) for _ in range(n))
                e=tuple((j,j+1,tuple(map(float,rng.uniform(-1,1,9)))) for j in range(n-1))+((0,n-1,tuple(map(float,rng.uniform(-1,1,9)))),)
                F=(0,1) if i%2 else ();u=((0,(.1,.2,-.4)),)
                a=interval(p,e,u,F);self.assertTrue(a.exact);np.testing.assert_allclose(a.interval,oracle(p,e,u,F),atol=1e-9,rtol=0.)
    def test_actual_eight_and_64_math(self):
        w,c,v,p,maps,_=fixture(21543);axes=FACETS
        for g in ('red','blue'):
            c.revise((report('obs-held-0',g,'held-0',{k:MIX for k in axes},3),),expected_digest=c.digest())
        path=PATHS[0];q=w.queries['held-0'];gen=c.digest()
        diff=tuple(float(i!=j) for i in range(3) for j in range(3));e=tuple((i,i+1,diff) for i in range(7))+((0,7,diff),)
        labels=tuple(LABELS[k] for k in target(dict(zip(axes,(MIX,)*8)),path,maps))
        a=read_junction(c,packet(q,axes,((MIX,)*8,)),v,p,path,labels,e)
        self.assertTrue(a.exact);self.assertFalse(a.execution_permitted);self.assertEqual(c.digest(),gen)
        r=interval((MIX,)*64,tuple((i,i+1,diff) for i in range(63))+((0,63,diff),))
        self.assertTrue(r.exact);self.assertLessEqual(r.cells,64*27)
        np.testing.assert_allclose(r.interval,(0.,64.),atol=1e-8)
if __name__=='__main__':unittest.main()
