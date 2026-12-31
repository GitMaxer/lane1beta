import unittest
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import PATHS,target,report
from experiments.knowledge_core_unification.hkb.contract import LABELS,encode,decode
from experiments.knowledge_core_unification.purple_vsa2_joint_trajectory_p101.test_joint_trajectory import alt,P,Q,MIX,AXES
from experiments.knowledge_core_unification.purple_vsa2_experience_joint_p106.test_experience_joint import setup,acquire
from ..y251.bounds import read_bounds,envelope
from ..y251.test_bounds import events
from .batch import batch_envelope,read_batch

class BatchTests(unittest.TestCase):
    def test_all_masks(self):
        rng=np.random.default_rng(21261);e=np.array(events(range(512))).reshape(-1,3,3)
        for i in range(6):
            p=rng.dirichlet(np.ones(3));q=rng.dirichlet(np.ones(3))
            actual=batch_envelope(p,q,e)
            expected=np.stack([envelope(p,q,m) for m in e])
            np.testing.assert_allclose(actual,expected,rtol=0.,atol=2e-15)
    def test_same_actual_owner(self):
        for seed in (21263,21267):
            w,c,s,v,p,maps,cohort=setup(seed);acquire(c,s,cohort);q=w.queries['held-0'];path=PATHS[0];gen=c.digest()
            dest=tuple(LABELS[i] for i in target(dict(zip(AXES,(MIX,MIX))),path,maps));ev=events(range(512))
            for width in (256,512):
                raw=alt(q,[(MIX,MIX),(P,Q)],masses=(.3,.7))
                for cond in (None,(0,1),(2,)):
                    a=read_bounds(c,raw,v,p,path,*dest,ev,given_left=cond,width=width,seed=seed)
                    b=read_batch(c,raw,v,p,path,*dest,ev,given_left=cond,width=width,seed=seed)
                    self.assertEqual((a.status,a.generation,a.packet_sha,a.exact_joint_available,a.denominator),(b.status,b.generation,b.packet_sha,b.exact_joint_available,b.denominator))
                    np.testing.assert_allclose(a.bounds,b.bounds,atol=2e-15,rtol=0.)
                doc=decode(raw)
                for x in doc['alternatives']:x['dependence']='independent'
                raw=encode(doc)
                a=read_bounds(c,raw,v,p,path,*dest,ev,width=width,seed=seed)
                b=read_batch(c,raw,v,p,path,*dest,ev,width=width,seed=seed)
                self.assertEqual(a.status,b.status);np.testing.assert_allclose(a.bounds,b.bounds,atol=2e-15,rtol=0.)
            self.assertEqual(c.digest(),gen)
            for g in ('red','blue'):
                c.revise((report('obs-held-0',g,'held-0',{AXES[0]:P,AXES[1]:MIX},2),),expected_digest=c.digest())
            raw=alt(q,[(P,P),(Q,Q)])
            a=read_batch(c,raw,v,p,path,*dest,ev)
            self.assertEqual(a.status,'alternative_refused');self.assertEqual(a.bounds,())
    def test_invalid_controls(self):
        with self.assertRaises(ValueError):batch_envelope([.3,.3,.4],[.3,.3,.4],np.ones((2,3,3)))
        with self.assertRaises(ValueError):batch_envelope([1.,1.,0.],[.3,.3,.4],np.ones((2,3,3),bool))
if __name__=='__main__':unittest.main()
