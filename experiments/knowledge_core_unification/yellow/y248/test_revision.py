import unittest
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark import pairs,orthogonal,sample,act
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Memory,learn_theta,Pair
from .revision import RevisionPlan

def setup(seed,width,n):
    rng=np.random.default_rng(seed);r=8
    u=np.linalg.qr(rng.normal(size=(width,r)))[0]
    t=learn_theta(width,r,pairs(rng,u,orthogonal(rng,r),'basis','r','basis',40))
    m=Memory(t);truth={}
    for role in ('A','B'):
        rot=orthogonal(rng,r);truth[role]=rot
        for p in pairs(rng,u,rot,'c',role,'fit'+role,n,noise=.06):assert m.acquire(p)
        assert m.certify('c',role,pairs(rng,u,rot,'c',role,'val'+role,24,noise=.06)).passed
    q=[sample(rng,u) for _ in range(24)]
    return rng,u,m,truth,q

def compare(seed,width,n,count):
    rng,u,m,truth,q=setup(seed,width,n)
    path=('A','B')*4
    oldmap=m._cert['c','A'].matrix;protected=m._cert['c','B'];theta=m.theta.pin
    changes=tuple((p.pin,Pair(p.context,p.role,p.group,p.source,p.revision+1,p.x,act(p.x,u,truth['A']))) for p in m.active('c','A')[:count])
    plan=RevisionPlan.compile(m,'c','A',changes);assert plan is not None
    forecast=plan.sensitivity(q,path);before=[m.compose(x,'c',path)[-1].vector for x in q]
    # Actual stock owner mutation with current external observations and independently generated validation.
    for old,p in changes:assert m.revoke(old) and m.acquire(p)
    assert plan.sensitivity(q,path) is None and m.read(q[0],'c','A').vector is None
    c=m.certify('c','A',pairs(rng,u,truth['A'],'c','A','newvalA',32,noise=.06));assert c and c.passed
    np.testing.assert_allclose(oldmap+plan.delta,c.matrix,atol=2e-13,rtol=1e-10)
    after=[m.compose(x,'c',path)[-1].vector for x in q]
    oracle=np.stack(q)
    for role in path: oracle=act(oracle,u,truth[role])
    eligible=np.array([a is not None and b is not None for a,b in zip(before,after)])
    # Keep refused queries in the ledger; only paired admitted paths have observed shift.
    aa=np.stack([a for a,ok in zip(before,eligible) if ok]);bb=np.stack([b for b,ok in zip(after,eligible) if ok])
    observed=np.linalg.norm(bb-aa,axis=1)
    np.testing.assert_allclose(forecast[eligible],observed,atol=2e-13,rtol=1e-8)
    err_before=np.linalg.norm(aa-oracle[eligible],axis=1);err_after=np.linalg.norm(bb-oracle[eligible],axis=1)
    assert m._cert['c','B'] is protected and m.theta.pin==theta
    return dict(seed=seed,width=width,n=n,revisions=count,queries=len(q),matched_admitted=int(eligible.sum()),
                before_refused=sum(x is None for x in before),after_refused=sum(x is None for x in after),
                max_map_delta=float(np.max(np.abs(oldmap+plan.delta-c.matrix))),
                max_path_error=float(np.max(np.abs(forecast[eligible]-observed))),protected_unchanged=True,theta_unchanged=True,
                mean_shift=float(observed.mean()),mean_error_before=float(err_before.mean()),mean_error_after=float(err_after.mean()),
                improved=int((err_after<err_before).sum()),worsened=int((err_after>err_before).sum()))

class RevisionTests(unittest.TestCase):
    def test_actual_mutation(self):
        for seed in (21181,21183):
            for width in (256,512):
                compare(seed,width,32,8)
    def test_guard(self):
        _,_,m,_,q=setup(21187,256,32);p=m.active('c','A')[0]
        new=Pair(p.context,p.role,p.group,p.source,p.revision+1,p.x,p.y+.01)
        c=RevisionPlan.compile(m,'c','A',((p.pin,new),))
        self.assertIsNone(replace(c,delta=c.delta*0).sensitivity(q,('A',)))
        with self.assertRaises(ValueError):RevisionPlan.compile(m,'c','A',((p.pin,replace(new,x=p.x+.01)),))
        with self.assertRaises(ValueError):RevisionPlan.compile(m,'c','A',((p.pin,replace(new,revision=p.revision)),))
        with self.assertRaises(ValueError):RevisionPlan.compile(m,'c','A',((p.pin,new),(p.pin,new)))
        self.assertTrue(c.current())
if __name__=='__main__':unittest.main()
