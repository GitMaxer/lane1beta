import unittest
from itertools import product
import numpy as np
from scipy.optimize import linprog
from experiments.knowledge_core_unification.hkb.bound_world import FACETS,PATHS,target,report
from experiments.knowledge_core_unification.hkb.contract import LABELS
from experiments.knowledge_core_unification.purple_vsa2_joint_trajectory_p101.test_joint_trajectory import P,Q,MIX
from ..y261.multifacet import system
from ..y261.test_multifacet import fixture,packet
from .forest import interval,read_graph

def oracle(p,edges,unary,F=()):
    A,b,_,states=system(p,F);c=np.zeros(len(states))
    for i,j,co in edges:c+=np.array(co).reshape(3,3)[states[:,i],states[:,j]]
    for i,co in unary:c+=np.array(co)[states[:,i]]
    a=linprog(c,A_eq=A,b_eq=b,bounds=(0,None),method='highs-ipm');z=linprog(-c,A_eq=A,b_eq=b,bounds=(0,None),method='highs-ipm')
    assert a.success and z.success
    return (a.fun,-z.fun)

class ForestTests(unittest.TestCase):
    def test_exact_forest(self):
        rng=np.random.default_rng(21511)
        for n in (3,4):
            for _ in range(12):
                p=tuple(rng.dirichlet(np.ones(3)) for _ in range(n))
                e=tuple((int(rng.integers(0,j)),j,tuple(map(float,rng.uniform(-1,1,9)))) for j in range(1,n))
                u=((0,tuple(map(float,rng.uniform(-1,1,3)))),)
                a=interval(p,e,u);self.assertTrue(a[2]);np.testing.assert_allclose(a[:2],oracle(p,e,u),atol=2e-12,rtol=0.)
    def test_cycle_is_not_sharp(self):
        diff=tuple(float(i!=j) for i in range(3) for j in range(3));p=(MIX,)*3
        e=((0,1,diff),(0,2,diff),(1,2,diff))
        a=interval(p,e);self.assertFalse(a[2]);np.testing.assert_allclose(a[:2],(0.,3.))
        np.testing.assert_allclose(oracle(p,e,()),(0.,2.))
        b=interval(p,e,factorized=(0,1,2));self.assertTrue(b[2]);np.testing.assert_allclose(b[:2],(1.5,1.5))
    def test_actual_eight(self):
        w,c,v,p,maps,_=fixture(21513);axes=FACETS
        for g in ('red','blue'):
            c.revise((report('obs-held-0',g,'held-0',{k:MIX for k in axes},3),),expected_digest=c.digest())
        path=PATHS[0];q=w.queries['held-0'];gen=c.digest()
        diff=tuple(float(i!=j) for i in range(3) for j in range(3));edges=tuple((i,i+1,diff) for i in range(7))
        labels=tuple(LABELS[k] for k in target(dict(zip(axes,(MIX,)*8)),path,maps))
        a=read_graph(c,packet(q,axes,((MIX,)*8,)),v,p,path,labels,edges)
        self.assertTrue(a.exact);self.assertFalse(a.execution_permitted)
        b=read_graph(c,packet(q,axes,((MIX,)*8,)),v,p,path,labels,edges+((0,7,diff),))
        self.assertFalse(b.exact);self.assertEqual(b.status,'safe_local_relaxation')
        self.assertEqual(c.digest(),gen)
if __name__=='__main__':unittest.main()
