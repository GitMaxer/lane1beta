from dataclasses import replace
import unittest
import numpy as np
from ..y245.test_influence import setup
from .group import GroupPlan

def groups(m):
    a=tuple(p.pin for p in m.active('c','A'));b=tuple(p.pin for p in m.active('c','B'))
    return (a[:1],a[:3],a[:8],a[:16],a[:2]+b[:2],a[:8]+b[:8],a[:30])

def direct(m,q,path,p):
    u=m.theta.basis;K=u.T@u; Ki=np.linalg.inv(K)
    base=np.stack(q)@u
    stock={k:m._cert['c',k].matrix for k in p.roles}
    def run(maps):
        z=base.copy()
        for role in path:z=z+(z@maps[role])@K
        return z
    a=run(stock);out=[]
    for group in p.groups:
        maps=dict(stock);ok=True
        for role in p.roles:
            rows=tuple(x for x in m.active('c',role) if x.pin not in group)
            A=np.stack([x.x for x in rows])@u;B=np.stack([x.y-x.x for x in rows])@u
            G=A.T@A;ev=np.linalg.eigvalsh(G)
            if len(A)<max(8,2*m.theta.rank) or ev[0]<=ev[-1]*1e-6:
                ok=False;break
            maps[role]=np.linalg.solve(G+1e-8*np.eye(m.theta.rank),A.T@B)
        d=(run(maps)-a)@Ki
        out.append(np.sqrt(np.maximum(0,np.einsum('qi,ij,qj->q',d,K,d))) if ok else np.full(len(q),np.nan))
    return np.stack(out)

class GroupTests(unittest.TestCase):
    def test_exact_and_repeated(self):
        for seed in (21161,21163):
            for width in (256,512):
                m,q=setup(seed,width,32);p=GroupPlan.compile(m,'c',('A','B'),groups(m))
                for path in (('A',),('A','B','A','A','B'),('B','A')*16):
                    actual,add=p.sensitivity(q,path);expected=direct(m,q,path,p)
                    np.testing.assert_allclose(actual,expected,rtol=1e-8,atol=2e-13,equal_nan=True)
                    np.testing.assert_allclose(actual[0],add[0],atol=2e-13)
                self.assertFalse(p.valid[-1]);self.assertTrue(p.current())
    def test_guard(self):
        m,q=setup(21167,256,32);g=groups(m);p=GroupPlan.compile(m,'c',('A','B'),g)
        with self.assertRaises(ValueError):GroupPlan.compile(m,'c',('A','B'),(('unknown',),))
        with self.assertRaises(ValueError):GroupPlan.compile(m,'c',('A','B'),((g[0][0],)*2,))
        self.assertIsNone(replace(p,maps=p.maps*0).sensitivity(q,('A',)))
        self.assertTrue(m.revoke(g[0][0]));self.assertIsNone(p.sensitivity(q,('A',)))
if __name__=='__main__':unittest.main()
