import unittest
from itertools import product
import numpy as np
from scipy.optimize import linprog
from experiments.knowledge_core_unification.hkb.bound_world import FACETS,PATHS,target,report
from experiments.knowledge_core_unification.hkb.contract import LABELS,encode,decode
from experiments.knowledge_core_unification.purple_vsa2_joint_trajectory_p101.test_joint_trajectory import P,Q,MIX
from ..y261.multifacet import system
from ..y261.test_multifacet import fixture,packet
from ..y262.test_rectangle import mask_event
from .conditional_rectangle import conditional,read_conditional

def oracle(branches,event,given,neg=False):
    n=len(event);cells=3**n;k=len(branches);mat=[];rhs=[]
    for i,(mass,p,F) in enumerate(branches):
        A,b,pp,states=system(p,F)
        if len(F)==n:
            A=np.eye(cells);b=np.prod(np.stack([v[states[:,j]] for j,v in enumerate(pp)]),axis=0)
        for a,v in zip(A,b,strict=True):
            z=np.zeros(cells*k);z[i*cells:(i+1)*cells]=a;mat.append(z);rhs.append(mass*v)
    A=np.stack(mat);b=np.array(rhs)
    G=np.array(mask_event(given,False),bool);E=np.array(mask_event(event,neg),bool)&G
    D=np.tile(G,k).astype(float);C=np.tile(E,k).astype(float)
    l=linprog(D,A_eq=A,b_eq=b,bounds=(0,None),method='highs');h=linprog(-D,A_eq=A,b_eq=b,bounds=(0,None),method='highs')
    assert l.success and h.success,(l.message,h.message,branches,event,given)
    if l.fun<=1e-10:return (l.fun,-h.fun),None
    AA=np.vstack((np.c_[A,-b],np.r_[D,0.]));bb=np.r_[np.zeros(len(b)),1.]
    lo=linprog(np.r_[C,0.],A_eq=AA,b_eq=bb,bounds=(0,None),method='highs')
    hi=linprog(-np.r_[C,0.],A_eq=AA,b_eq=bb,bounds=(0,None),method='highs')
    assert lo.success and hi.success
    return (l.fun,-h.fun),(lo.fun,-hi.fun)

class ConditionalRectangleTests(unittest.TestCase):
    def test_fractional_oracle(self):
        rng=np.random.default_rng(21491)
        for n in (3,4):
            for i in range(32):
                p=tuple(rng.dirichlet(np.ones(3)) for _ in range(n));q=tuple(rng.dirichlet(np.ones(3)) for _ in range(n))
                branches=((.3,p,(0,1) if i%2 else ()),(.7,q,tuple(range(n)) if i%3==0 else ()))
                e=tuple(map(int,rng.integers(1,8,n)));g=tuple(map(int,rng.integers(3,8,n)));neg=bool(i%2)
                a=conditional(branches,e,g,neg);sup,b=oracle(branches,e,g,neg)
                np.testing.assert_allclose(a.condition_mass,sup,atol=2e-12,rtol=0.)
                if b is None:self.assertIsNone(a.interval)
                else:np.testing.assert_allclose(a.interval,b,atol=1e-10,rtol=0.)
        p=(MIX,)*64
        a=conditional(((1.,p,tuple(range(64))),),(1,)*64,(7,)*64)
        np.testing.assert_allclose(a.interval,(2.**-64,)*2,atol=1e-25,rtol=0.)
    def test_actual_eight_facets_and_refusal(self):
        w,c,v,p,maps,_=fixture(21493);axes=FACETS
        for g in ('red','blue'):
            c.revise((report('obs-held-0',g,'held-0',{k:MIX for k in axes},3),),expected_digest=c.digest())
        path=PATHS[0];q=w.queries['held-0'];gen=c.digest()
        for n in (3,4,8):
            aa=axes[:n];labels=tuple(LABELS[k] for k in target(dict(zip(aa,(MIX,)*n)),path,maps))
            raw=packet(q,aa,((MIX,)*n,(P,)*n),mass=(.3,.7))
            req=(((1,)*n,(7,)*n,False),((7,)*n,(7,)*n,False),((1,)*n,(0,)*n,False))
            a=read_conditional(c,raw,v,p,path,labels,req,width=512,seed=21493)
            self.assertEqual(a.status,'conditional_candidate');self.assertFalse(a.execution_permitted)
            np.testing.assert_allclose(a.results[1].interval,(1.,1.),atol=1e-12)
            self.assertIsNone(a.results[2].interval)
        self.assertEqual(c.digest(),gen)
if __name__=='__main__':unittest.main()
