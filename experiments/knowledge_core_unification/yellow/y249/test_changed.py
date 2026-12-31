from dataclasses import replace
import unittest
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark import pairs,sample,act
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Pair
from ..y248.test_revision import setup
from .changed import ChangedPlan

def compare(seed,width,n,count):
    rng,u,m,truth,q=setup(seed,width,n);path=('A','B')*4
    oldmap=m._cert['c','A'].matrix;protected=m._cert['c','B'];theta=m.theta.pin
    changes=[]
    for p in m.active('c','A')[:count]:
        x=sample(rng,u);changes.append((p.pin,Pair(p.context,p.role,p.group,p.source,p.revision+1,x,act(x,u,truth['A']))))
    plan=ChangedPlan.compile(m,'c','A',tuple(changes));assert plan is not None
    forecast=plan.sensitivity(q,path);before=[m.compose(x,'c',path)[-1].vector for x in q]
    # Revoke all old revisions before the stock acquisition, matching the final scenario.
    for old,p in changes:assert m.revoke(old)
    for old,p in changes:assert m.acquire(p)
    assert plan.sensitivity(q,path) is None and m.read(q[0],'c','A').vector is None
    c=m.certify('c','A',pairs(rng,u,truth['A'],'c','A','changedvalA',32,noise=.06));assert c and c.passed
    np.testing.assert_allclose(oldmap+plan.delta,c.matrix,atol=2e-13,rtol=1e-10)
    after=[m.compose(x,'c',path)[-1].vector for x in q]
    ok=np.array([a is not None and b is not None for a,b in zip(before,after)])
    a=np.stack([v for v,k in zip(before,ok) if k]);b=np.stack([v for v,k in zip(after,ok) if k])
    observed=np.linalg.norm(b-a,axis=1);np.testing.assert_allclose(forecast[ok],observed,atol=2e-13,rtol=1e-8)
    oracle=np.stack(q)
    for role in path:oracle=act(oracle,u,truth[role])
    e0=np.linalg.norm(a-oracle[ok],axis=1);e1=np.linalg.norm(b-oracle[ok],axis=1)
    assert m._cert['c','B'] is protected and m.theta.pin==theta
    return dict(seed=seed,width=width,n=n,revisions=count,mode=plan.mode,queries=len(q),matched=int(ok.sum()),
                before_refused=sum(x is None for x in before),after_refused=sum(x is None for x in after),
                max_map_delta=float(np.max(np.abs(oldmap+plan.delta-c.matrix))),
                max_path_error=float(np.max(np.abs(forecast[ok]-observed))),theta_unchanged=True,protected_unchanged=True,
                mean_error_before=float(e0.mean()),mean_error_after=float(e1.mean()),improved=int((e1<e0).sum()),worsened=int((e1>e0).sum()))

class ChangedTests(unittest.TestCase):
    def test_signed_and_direct_actual(self):
        for seed in (21201,21203):
            for width in (256,512):
                self.assertEqual(compare(seed,width,32,1)['mode'],'signed_woodbury')
                self.assertEqual(compare(seed,width,32,8)['mode'],'direct')
    def test_admission_boundaries(self):
        rng,u,m,truth,q=setup(21207,256,32);p,s=m.active('c','A')[:2]
        x=sample(rng,u);rev=Pair(p.context,p.role,p.group,p.source,p.revision+1,x,act(x,u,truth['A']))
        plan=ChangedPlan.compile(m,'c','A',((p.pin,rev),));self.assertTrue(plan.current())
        self.assertIsNone(replace(plan,delta=plan.delta*0).sensitivity(q,('A',)))
        with self.assertRaises(ValueError):ChangedPlan.compile(m,'c','A',((p.pin,replace(rev,x=s.x)),))
        with self.assertRaises(ValueError):ChangedPlan.compile(m,'c','A',((p.pin,replace(rev,revision=p.revision)),))
        with self.assertRaises(ValueError):ChangedPlan.compile(m,'c','A',((p.pin,replace(rev,source='alien')),))
        self.assertTrue(plan.current())
if __name__=='__main__':unittest.main()
