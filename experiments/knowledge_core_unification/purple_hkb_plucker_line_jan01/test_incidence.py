import unittest
import numpy as np
from ..purple_hkb_continuous_adapter_jan01.test_adapter import Lib
from ..purple_hkb_continuous_adapter_jan01.fixture import choose
from ..purple_hkb_triple_route_jan01.routes import all_cells
from ..purple_hkb_boolean_route_jan01.lookup import design
from .incidence import kernel,chart,chart_and_bound,fit_candidate,Candidate,predict,validate_guard,initial_theta
from ..purple_hkb_continuous_adapter_jan01.learned_control import matrix,pred_jac,robust
class Incidence(unittest.TestCase):
    def setUp(self):
        self.lib=Lib();self.cells=all_cells(0);p=list(map(tuple,self.cells));c,p,_=choose(p,32,1);g,p,_=choose(p,32,2);x,p,_=choose(p,24,3)
        self.x=np.array(x);self.c=np.array(c);self.g=np.array(g)
        theta=np.r_[np.random.default_rng(42).normal(size=4)*.06,np.random.default_rng(43).normal(size=4)*.05,.31,.72]
        self.truth=Candidate(0,2,(0,3),theta.astype('<f8').tobytes(),1e-12)
        self.y=predict(self.lib,self.truth,self.x);self.cy=predict(self.lib,self.truth,self.c);self.gy=predict(self.lib,self.truth,self.g)
    def test_exact_global_line(self):
        c,m=fit_candidate(self.lib,0,0,2,self.x,self.y,self.c,self.cy,1e-12)
        self.assertIsNotNone(c,m);self.assertTrue(m['global_accepted'],m)
        self.assertTrue(m['incidence']['robust_kernel_dim1']);self.assertLess(m['bound']['global_output_bound'],1e-6)
        np.testing.assert_allclose(predict(self.lib,c,self.cells),predict(self.lib,self.truth,self.cells),rtol=0,atol=1e-10)
        self.assertTrue(validate_guard(self.lib,c,0,self.g,self.gy)[0])
    def test_uncertainty_bounds_feasible_perturbation(self):
        A=design(self.lib,0,self.x);D=design(self.lib,0,self.cells);eps=1e-7
        K,m=kernel(A,self.y,self.x[:,2],4,eps);self.assertIsNotNone(K,m)
        coeff,b=chart_and_bound(A,self.y,self.x[:,2],D,self.cells[:,2],4,eps,self.truth.theta(),self.truth.anchors,K)
        self.assertIsNotNone(coeff,b)
        # Feasible perturbation of actual coefficient line, with every
        # observed fit residual inside declared bound.
        th=self.truth.theta().copy();th[0]+=eps/(2*max(abs(A[:,0])));other=Candidate(0,2,self.truth.anchors,th.astype('<f8').tobytes(),eps)
        self.assertLessEqual(np.max(abs(predict(self.lib,other,self.x)-self.y)),eps)
        diff=np.max(abs(predict(self.lib,other,self.cells)-predict(self.lib,self.truth,self.cells)))
        self.assertLessEqual(diff,b['global_output_bound'])
        rng=np.random.default_rng(9987);accepted=0
        for _ in range(64):
            direction=rng.normal(size=len(th));scale=1e-5
            for k in range(24):
                pert=Candidate(0,2,self.truth.anchors,(self.truth.theta()+scale*direction).astype('<f8').tobytes(),eps)
                if np.max(abs(predict(self.lib,pert,self.x)-self.y))<=eps:break
                scale/=2
            else:continue
            self.assertLessEqual(np.max(abs(predict(self.lib,pert,self.cells)-predict(self.lib,self.truth,self.cells))),b['global_output_bound']);accepted+=1
        self.assertEqual(accepted,64)
    def test_non_collinear_and_insufficient(self):
        A=design(self.lib,0,self.x);z=self.x[:,2];rng=np.random.default_rng(77);B=rng.normal(size=(4,4))*.04;y=.5+np.sum(A*B[z],axis=1)
        K,m=kernel(A,y,z,4,1e-8);self.assertIsNone(K,m)
        K,m=kernel(A[:4],y[:4],z[:4],4,1e-8);self.assertIsNone(K,m)
        with self.assertRaises(ValueError):chart(np.eye(5)[:,:2])
    def test_two_distinct_lines_local_full_global_ambiguous(self):
        rng=np.random.default_rng(5507);n=4;a=(0,1)
        t1=np.r_[rng.normal(size=8)*.08,.3,.8];t2=np.r_[rng.normal(size=8)*.08,.7,-.4]
        B,V,_=matrix(t1,n,1,a);P=B[0]+V@B[1:];B,V,_=matrix(t2,n,1,a);Q=B[0]+V@B[1:]
        A=[];y=[];z=[]
        for k in range(n):
            M=np.linalg.svd((P[k]-Q[k]).reshape(1,-1),full_matrices=True)[2][1:]
            A.extend(M);y.extend(.5+M@P[k]);z.extend([k]*3)
        A=np.array(A);y=np.array(y);z=np.array(z)
        for t in (t1,t2):
            r,J=pred_jac(t,A,z,n,1,a);np.testing.assert_allclose(r,y,atol=1e-12);self.assertTrue(robust(J,10)[0])
        K,m=kernel(A,y,z,n,1e-12);self.assertIsNone(K,m);self.assertEqual(m['reason'],'no robust one-dimensional incidence kernel')
    def test_independent_guard_refusal(self):
        self.assertFalse(validate_guard(self.lib,self.truth,0,self.g,self.gy+.01)[0])
        x=self.cells[~((self.cells[:,0]==0)&(self.cells[:,2]==1))]
        self.assertFalse(validate_guard(self.lib,self.truth,0,x,predict(self.lib,self.truth,x))[0])
if __name__=='__main__':unittest.main()
