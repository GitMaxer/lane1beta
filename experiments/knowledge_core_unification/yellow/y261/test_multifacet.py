import unittest
from itertools import product
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import FACETS,PATHS,target,report
from experiments.knowledge_core_unification.hkb.contract import LABELS,encode,decode
from experiments.knowledge_core_unification.purple_vsa2_joint_trajectory_p101.test_joint_trajectory import P,Q,MIX
from experiments.knowledge_core_unification.purple_vsa2_experience_joint_p106.test_experience_joint import setup,acquire
from .multifacet import envelope,read_bounds

def fixture(seed):
    w,c,s,v,p,maps,cohort=setup(seed);acquire(c,s,cohort);axes=FACETS[:4]
    for g in ('red','blue'):
        c.revise((report('obs-held-0',g,'held-0',{k:MIX for k in axes},2),),expected_digest=c.digest())
    return w,c,v,p,maps,axes
def packet(q,axes,rows,ind=False,mass=None):
    data=decode(q);data['version']='hkb.alternatives.v1';data.pop('micro');data.pop('levels')
    for k in axes:data['cue64'][k]=1.
    data['alternatives']=[dict(id=f'parse-{i}',mass=1/len(rows) if mass is None else mass[i],dependence='independent' if ind else 'unknown',
        levels={LABELS[k]:(k*7+1)%64 for k in axes},micro={LABELS[k]:list(a) for k,a in zip(axes,row,strict=True)}) for i,row in enumerate(rows)]
    return encode(data)

class MultiTests(unittest.TestCase):
    def test_parity_and_conjunction(self):
        for n in (3,4):
            states=list(product(range(3),repeat=n));m=(MIX,)*n
            parity=tuple(sum(s)%2==0 for s in states)
            np.testing.assert_allclose(envelope(m,parity)[:2],(0.,1.),atol=1e-10)
            np.testing.assert_allclose(envelope(m,parity,tuple(range(n)))[:2],(.5,.5),atol=1e-12)
            one=tuple(all(j==0 for j in s) for s in states)
            np.testing.assert_allclose(envelope(m,one)[:2],(0.,.5),atol=1e-10)
            # Known pair factors tighten the triple conjunction; no other independence invented.
            a=envelope(m,one,(0,1))
            self.assertLessEqual(a[1],.25+1e-10)
    def test_actual_owner(self):
        w,c,v,p,maps,axes=fixture(21451);q=w.queries['held-0'];gen=c.digest()
        for n in (3,4):
            aa=axes[:n];path=PATHS[0];labels=tuple(LABELS[k] for k in target(dict(zip(aa,(MIX,)*n)),path,maps))
            states=list(product(range(3),repeat=n));ev=(tuple(True for _ in states),tuple(False for _ in states),tuple(sum(x)%2==0 for x in states))
            raw=packet(q,aa,((MIX,)*n,))
            a=read_bounds(c,raw,v,p,path,labels,ev,width=256,seed=21451)
            self.assertEqual(a.status,'bounded_inferred_candidate');self.assertFalse(a.execution_permitted)
            np.testing.assert_allclose(a.intervals[0],(1.,1.),atol=1e-10);np.testing.assert_allclose(a.intervals[1],(0.,0.),atol=1e-10)
            raw=packet(q,aa,((MIX,)*n,),ind=True)
            b=read_bounds(c,raw,v,p,path,labels,ev,width=512,seed=21451)
            self.assertEqual(b.status,'bounded_inferred_candidate');self.assertAlmostEqual(b.intervals[-1][0],b.intervals[-1][1])
        self.assertEqual(c.digest(),gen)
        # Actual source correction denies incompatible categorical branch.
        for g in ('red','blue'):
            c.revise((report('obs-held-0',g,'held-0',{k:P for k in axes},3),),expected_digest=c.digest())
        raw=packet(q,axes[:3],((P,)*3,(Q,)*3))
        labels=tuple(LABELS[k] for k in target(dict(zip(axes[:3],(P,)*3)),PATHS[0],maps))
        a=read_bounds(c,raw,v,p,PATHS[0],labels,((True,)*27,))
        self.assertEqual(a.status,'alternative_refused');self.assertEqual(a.intervals,())
if __name__=='__main__':unittest.main()
