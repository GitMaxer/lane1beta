import unittest
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark import pairs,orthogonal,sample
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Memory, learn_theta
from .influence import DeletionPlan

def setup(seed,width,n):
    rng=np.random.default_rng(seed);r=8
    u=np.linalg.qr(rng.normal(size=(width,r)))[0]
    t=learn_theta(width,r,pairs(rng,u,orthogonal(rng,r),'basis','r','basis',32))
    m=Memory(t)
    for k in ('A','B'):
        rot=orthogonal(rng,r)
        for p in pairs(rng,u,rot,'c',k,'fit'+k,n,noise=.06):assert m.acquire(p)
        assert m.certify('c',k,pairs(rng,u,rot,'c',k,'val'+k,24,noise=.06)).passed
    q=[sample(rng,u) for _ in range(12)]
    return m,q

def reference(m,q,path,p):
    u=m.theta.basis; K=u.T@u
    stock={k:m._cert['c',k].matrix for k in set(path)}
    a=np.stack(q)@u
    def run(maps):
        z=a.copy()
        for k in path:z=z+(z@maps[k])@K
        return z
    base=run(stock);out=[]
    for role,pin in p.sources:
        rows=[x for x in m.active('c',role) if x.pin!=pin]
        x=np.stack([x.x@u for x in rows]);b=np.stack([(x.y-x.x)@u for x in rows])
        G=x.T@x; e=np.linalg.eigvalsh(G)
        if len(rows)<max(8,2*m.theta.rank) or e[0]<=e[-1]*1e-6:
            out.append(np.full(len(q),np.nan));continue
        maps=dict(stock);maps[role]=np.linalg.solve(G+1e-8*np.eye(len(G)),x.T@b)
        d=(run(maps)-base)@np.linalg.inv(K)
        out.append(np.sqrt(np.maximum(0,np.einsum('qi,ij,qj->q',d,K,d))))
    return np.stack(out)

def projected_reference(m,q,path,p):
    """Strong baseline: project once, direct gram and solve per omitted source."""
    u=m.theta.basis; K=u.T@u
    stock={k:m._cert['c',k].matrix for k in set(p.roles)}
    a=np.stack(q)@u
    def run(maps):
        z=a.copy()
        for k in path:z=z+(z@maps[k])@K
        return z
    base=run(stock);out=[]
    for role in p.roles:
        rows=m.active('c',role)
        X=np.stack([x.x for x in rows]);Y=np.stack([x.y for x in rows])
        A=X@u;B=(Y-X)@u
        for j in range(len(rows)):
            flag=np.arange(len(rows))!=j;x=A[flag];b=B[flag]
            G=x.T@x;e=np.linalg.eigvalsh(G)
            if len(x)<max(8,2*m.theta.rank) or e[0]<=e[-1]*1e-6:
                out.append(np.full(len(q),np.nan));continue
            maps=dict(stock);maps[role]=np.linalg.solve(G+1e-8*np.eye(len(G)),x.T@b)
            d=(run(maps)-base)@np.linalg.inv(K)
            out.append(np.sqrt(np.maximum(0,np.einsum('qi,ij,qj->q',d,K,d))))
    return np.stack(out)

class InfluenceTests(unittest.TestCase):
    def test_exact_multihop_and_unchanged(self):
        for seed in (21101,21103):
            for width in (256,512):
                m,q=setup(seed,width,32);p=DeletionPlan.compile(m,'c',('A','B'))
                assert p is not None
                pins=p.pins; theta=m.theta.pin
                for path in (('A',),('A','B','A','B','A'),('B','A')*8):
                    np.testing.assert_allclose(p.sensitivity(q,path),reference(m,q,path,p),atol=2e-13,rtol=1e-8)
                self.assertEqual(p.pins,pins);self.assertEqual(m.theta.pin,theta)
                self.assertTrue(p.current())
    def test_stale_and_forged(self):
        m,q=setup(21107,256,32);p=DeletionPlan.compile(m,'c',('A','B'))
        self.assertIsNone(replace(p,variants=p.variants*0).sensitivity(q,('A',)))
        self.assertTrue(m.revoke(p.sources[0][1]));self.assertIsNone(p.sensitivity(q,('A',)))
        self.assertIsNone(m.read(q[0],'c','A').vector)
    def test_support_floor(self):
        m,q=setup(21109,256,16);p=DeletionPlan.compile(m,'c',('A','B'))
        self.assertTrue(np.isnan(p.sensitivity(q,('A','B'))).all())
if __name__=='__main__':unittest.main()
