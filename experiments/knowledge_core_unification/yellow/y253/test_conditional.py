import unittest
import numpy as np
from scipy.optimize import linprog
from experiments.knowledge_core_unification.hkb.bound_world import PATHS,target,report
from experiments.knowledge_core_unification.hkb.contract import LABELS,encode,decode
from experiments.knowledge_core_unification.purple_vsa2_joint_trajectory_p101.test_joint_trajectory import alt,P,Q,MIX,AXES
from experiments.knowledge_core_unification.purple_vsa2_experience_joint_p106.test_experience_joint import setup,acquire
from ..y251.test_bounds import events
from .conditional import mixtures,conditional,read_conditional,vertices

def oracle(branches,event,given):
    """Independent Charnes-Cooper LP on 9 joint cells/branch and scale."""
    n=len(branches);E=np.array(event,bool)&np.array(given,bool);F=np.array(given,bool)
    eq=np.zeros((6,9))
    for i in range(3):eq[i,i*3:i*3+3]=1
    for j in range(3):eq[3+j,j::3]=1
    # Constraints for the weighted branch mass; fixed known product uses cell equality.
    rows=[];rhs=[]
    for i,(mass,p,q,known) in enumerate(branches):
        a=np.eye(9) if known else eq
        b=mass*(np.outer(p,q).ravel() if known else np.r_[p,q])
        for z,v in zip(a,b,strict=True):
            row=np.zeros(9*n);row[9*i:9*i+9]=z;rows.append(row);rhs.append(v)
    A=np.stack(rows);b=np.array(rhs);D=np.tile(F,n).astype(float);C=np.tile(E,n).astype(float)
    l=linprog(D,A_eq=A,b_eq=b,bounds=(0,None),method='highs');h=linprog(-D,A_eq=A,b_eq=b,bounds=(0,None),method='highs')
    assert l.success and h.success
    if l.fun<=1e-10:return (l.fun,-h.fun),None
    AA=np.vstack((np.c_[A,-b],np.r_[D,0.]));bb=np.r_[np.zeros(len(b)),1.]
    lo=linprog(np.r_[C,0.],A_eq=AA,b_eq=bb,bounds=(0,None),method='highs')
    hi=linprog(-np.r_[C,0.],A_eq=AA,b_eq=bb,bounds=(0,None),method='highs')
    assert lo.success and hi.success
    return (l.fun,-h.fun),(lo.fun,-hi.fun)

class ConditionalTests(unittest.TestCase):
    def test_vertices_against_fractional_lp(self):
        rng=np.random.default_rng(21281)
        for i in range(4):
            p=rng.dirichlet(np.ones(3));q=rng.dirichlet(np.ones(3))
            vertices(p,q)
            branches=((.3,p,q,False),(.7,np.array([.5,.5,0.]),np.array([.5,0.,.5]),i%2==0))
            mix=mixtures(branches)
            for e,g in zip(events(rng.integers(0,512,24)),events(rng.integers(0,512,24))):
                a=conditional(mix,e,g);sup,b=oracle(branches,e,g)
                np.testing.assert_allclose(a.condition_mass,sup,atol=2e-12,rtol=0.)
                if b is None:self.assertIsNone(a.interval)
                else:np.testing.assert_allclose(a.interval,b,atol=2e-11,rtol=0.)
    def test_same_owner_condition_and_refusal(self):
        w,c,s,v,p,maps,cohort=setup(21283);acquire(c,s,cohort);q=w.queries['held-0'];path=PATHS[0];gen=c.digest()
        dest=tuple(LABELS[i] for i in target(dict(zip(AXES,(MIX,MIX))),path,maps))
        raw=alt(q,[(MIX,MIX),(P,Q)],masses=(.3,.7));j=c.read_alternatives(raw,v,p,path)
        requests=tuple(zip(events((1,1,511,0)),events((511,0,511,511))))
        a=read_conditional(c,raw,v,p,path,*dest,requests)
        self.assertEqual(a.status,'conditional_candidate')
        self.assertFalse(a.execution_permitted);self.assertIsNone(a.results[1].interval)
        np.testing.assert_allclose(a.results[2].interval,(1.,1.),atol=1e-12)
        np.testing.assert_allclose(a.results[3].interval,(0.,0.),atol=1e-12)
        self.assertEqual(c.digest(),gen)
        doc=decode(alt(q,[(P,P),(Q,Q)]));doc['alternatives'][1]['levels'][LABELS[AXES[0]]]+=1
        self.assertEqual(read_conditional(c,encode(doc),v,p,path,*dest,requests).status,'alternative_refused')
if __name__=='__main__':unittest.main()
