import unittest
import numpy as np
from .proof import dual_bound,hybrid,validate_guard,guard_unrestricted,fit_unrestricted,Unrestricted
from ..purple_hkb_continuous_adapter_jan01.test_adapter import Lib
from ..purple_hkb_continuous_adapter_jan01.fixture import choose
from ..purple_hkb_triple_route_jan01.routes import all_cells
from ..purple_hkb_plucker_line_jan01 import incidence as line
class Proof(unittest.TestCase):
    def test_lp_dual_strict_improvement_and_perturbation(self):
        A=np.vstack((np.eye(4),np.repeat([[.05,0,0,0]],40,axis=0)));D=np.asarray([[15.,0,0,0],[0,1.,0,0],[1.,2.,3.,4.],[0,0,0,1.]]);beta=np.array([.03,.04,-.01,.02]);y=A@beta;eps=5e-8
        b,m=dual_bound(A,y,beta,D,4,eps,False);a,q=dual_bound(A,y,beta,D,4,eps,True)
        self.assertGreater(b[0],1e-6);self.assertLess(a[0],1e-6);self.assertGreater(q['lp_wins'],0);self.assertTrue((a<=b).all())
        rng=np.random.default_rng(42)
        for _ in range(128):
            v=rng.uniform(-eps,eps,4);self.assertLessEqual(np.max(abs(A@v)),eps);self.assertTrue((abs(D@v)<=a).all())
    def test_nonzero_observed_residual_charged(self):
        A=np.eye(4);D=np.eye(4);beta=np.zeros(4);y=np.array([3e-8,-2e-8,1e-8,4e-8]);b,m=dual_bound(A,y,beta,D,4,5e-8,True)
        self.assertTrue((b>=abs(y)+5e-8).all())
    def test_exact_scope_span_and_ambiguous_refusal(self):
        A=np.eye(4)[:2];D=np.array([[1.,2,0,0],[-1.,1.,0,0]]);beta=np.array([.1,.2,.3,.4]);b,m=dual_bound(A,A@beta,beta,D,2,5e-8,False);self.assertIsNotNone(b,m)
        bad,m=dual_bound(A,A@beta,beta,np.vstack((D,[0,0,1,0])),3,5e-8,True);self.assertIsNone(bad)
        A=np.diag([1.,1.,1.,1e-8]);b,m=dual_bound(A,A@beta,beta,np.eye(4),4,5e-8,False);self.assertIsNone(b)
    def test_unrestricted_strong_bound_and_guard(self):
        lib=Lib();cells=all_cells(0);pool=list(map(tuple,cells));x,p,_=choose(pool,48,1);c,p,_=choose(p,48,2);g,p,_=choose(p,48,3);x=np.asarray(x);c=np.asarray(c);g=np.asarray(g)
        theta=np.r_[np.random.default_rng(42).normal(size=4)*.03,np.random.default_rng(43).normal(size=4)*.025,.31,.72];truth=line.Candidate(0,2,(0,3),theta.astype('<f8').tobytes(),5e-8);y=line.predict(lib,truth,x);cy=line.predict(lib,truth,c);gy=line.predict(lib,truth,g)
        a,r=fit_unrestricted(lib,0,2,x,y,c,cy,5e-8,True);self.assertIsNotNone(a,r)
        self.assertTrue(guard_unrestricted(lib,a,g,gy)[0]);self.assertFalse(guard_unrestricted(lib,a,g,gy+.01)[0]);self.assertFalse(guard_unrestricted(lib,a,g[g[:,2]!=0],gy[g[:,2]!=0])[0])
        q=hybrid(lib,truth,1,x,y,c,5e-8,True);self.assertEqual(len(q['category_bounds']),4)
if __name__=='__main__':unittest.main()
