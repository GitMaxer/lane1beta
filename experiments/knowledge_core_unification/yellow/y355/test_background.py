import unittest
import numpy as np
from .background import fit,apply,raw_center
from ..y350.relation import perm
class TestBG(unittest.TestCase):
    def test_generated_exact_background(self):
        rng=np.random.default_rng(42);n=rng.normal(size=(2,128));n-=n.mean(axis=1,keepdims=True);s=rng.normal(size=(2,128));s-=s.mean(axis=1,keepdims=True)
        seed=23801;A=n+s;B=np.stack([n[z,perm(seed,z,'B')]+s[z] for z in range(2)]);C=np.stack([n[z,perm(seed,z,'C')]+s[z] for z in range(2)])
        learned,_=fit(A,B,C,seed)
        for ctx in ('D','E'):
            physical=np.stack([n[z]+s[z,np.argsort(perm(seed,z,ctx))] for z in range(2)])
            u=apply(physical,n,seed,ctx);np.testing.assert_allclose(u,A.reshape(-1)/np.linalg.norm(A),atol=1e-12)
            self.assertLess(float(np.linalg.norm(apply(physical,learned,seed,ctx)-u)),.01)
if __name__=='__main__':unittest.main()
