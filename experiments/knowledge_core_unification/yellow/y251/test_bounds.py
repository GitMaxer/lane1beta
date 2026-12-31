import unittest
import numpy as np
from scipy.optimize import linprog
from experiments.knowledge_core_unification.hkb.bound_world import PATHS,target
from experiments.knowledge_core_unification.hkb.contract import LABELS,encode,decode
from experiments.knowledge_core_unification.purple_vsa2_joint_trajectory_p101.test_joint_trajectory import alt,P,Q,MIX,AXES
from experiments.knowledge_core_unification.purple_vsa2_experience_joint_p106.test_experience_joint import setup,acquire
from .bounds import envelope,read_bounds

def oracle(p,q,event):
    eq=np.zeros((6,9))
    for i in range(3):eq[i,i*3:i*3+3]=1
    for j in range(3):eq[3+j,j::3]=1
    c=np.asarray(event,float).ravel()
    a=linprog(c,A_eq=eq,b_eq=np.r_[p,q],bounds=(0,None),method='highs')
    b=linprog(-c,A_eq=eq,b_eq=np.r_[p,q],bounds=(0,None),method='highs')
    assert a.success and b.success
    return a.fun,-b.fun

def events(numbers):return tuple(tuple(bool(k&(1<<i)) for i in range(9)) for k in numbers)

class BoundsTests(unittest.TestCase):
    def test_exact_finite_cut(self):
        rng=np.random.default_rng(21241)
        for p,q in ((np.array([.5,.5,0]),np.array([.5,.5,0])),(rng.dirichlet(np.ones(3)),rng.dirichlet(np.ones(3)))):
            for event in events(range(0,512,7)):
                e=np.array(event).reshape(3,3)
                np.testing.assert_allclose(envelope(p,q,e),oracle(p,q,e),atol=2e-12,rtol=0.)
    def test_actual_owner_unknown_and_known(self):
        w,c,s,v,p,maps,cohort=setup(21243);acquire(c,s,cohort);q=w.queries['held-0'];path=PATHS[0]
        dest=tuple(LABELS[i] for i in target(dict(zip(AXES,(MIX,MIX))),path,maps));x,y=dest
        packet=alt(q,[(MIX,MIX)]);j=c.read_alternatives(packet,v,p,path)
        self.assertIsNone(j.pair(x,y));before=c.digest()
        ev=events((0,1,1+16+256,511))
        a=read_bounds(c,packet,v,p,path,x,y,ev)
        self.assertFalse(a.exact_joint_available);self.assertEqual(a.status,'bounded_inferred_candidate')
        self.assertEqual(a.bounds[0],(0.,0.));np.testing.assert_allclose(a.bounds[-1],(1.,1.),atol=1e-12)
        self.assertTrue(any(hi-lo>1e-4 for lo,hi in a.bounds))
        b=read_bounds(c,packet,v,p,path,x,y,ev,given_left=(0,1));self.assertFalse(b.execution_permitted)
        np.testing.assert_allclose(b.bounds[-1],(1.,1.),atol=1e-12)
        doc=decode(packet);doc['alternatives'][0]['dependence']='independent';packet=encode(doc)
        j=c.read_alternatives(packet,v,p,path);a=read_bounds(c,packet,v,p,path,x,y,ev)
        self.assertTrue(a.exact_joint_available)
        for event,(lo,hi) in zip(ev,a.bounds):
            expected=np.sum(np.array(j.pair(x,y))[np.array(event).reshape(3,3)])
            np.testing.assert_allclose([lo,hi],[expected,expected],atol=1e-12)
        self.assertEqual(c.digest(),before)
    def test_failed_alternative_no_invented_bound(self):
        w,c,s,v,p,maps,cohort=setup(21247);acquire(c,s,cohort);q=w.queries['held-0'];path=PATHS[0]
        dest=tuple(LABELS[i] for i in target(dict(zip(AXES,(P,P))),path,maps))
        doc=decode(alt(q,[(P,P),(Q,Q)]));doc['alternatives'][1]['levels'][LABELS[AXES[0]]]+=1
        a=read_bounds(c,encode(doc),v,p,path,*dest,events((1,511)))
        self.assertEqual(a.status,'alternative_refused');self.assertEqual(a.bounds,())
if __name__=='__main__':unittest.main()
