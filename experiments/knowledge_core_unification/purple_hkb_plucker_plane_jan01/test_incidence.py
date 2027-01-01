import unittest
import numpy as np
from ..purple_hkb_continuous_adapter_jan01.test_adapter import Lib
from ..purple_hkb_continuous_adapter_jan01.fixture import choose
from ..purple_hkb_triple_route_jan01.routes import all_cells
from ..purple_hkb_boolean_route_jan01.lookup import design
from ..purple_hkb_continuous_adapter_jan01.learned_control import matrix,pred_jac,robust
from ..purple_hkb_plucker_line_jan01.incidence import Candidate as Line,predict as line_predict
from .incidence import kernel,chart,chart_and_bound,fit_candidate,Candidate,predict,validate_guard,wedge3,dual3,wedge,directional_category,plane_from_theta
class Plane(unittest.TestCase):
    def setUp(self):
        self.lib=Lib();self.cells=all_cells(0);p=list(map(tuple,self.cells));c,p,_=choose(p,32,1);g,p,_=choose(p,32,2);x,p,_=choose(p,24,3)
        self.x=np.array(x);self.c=np.array(c);self.g=np.array(g)
        theta=np.r_[np.random.default_rng(42).normal(size=4)*.06,np.random.default_rng(43).normal(size=8)*.05,.31,.72]
        self.truth=Candidate(0,2,(0,1,2),theta.astype('<f8').tobytes(),1e-12)
        self.y=predict(self.lib,self.truth,self.x);self.cy=predict(self.lib,self.truth,self.c);self.gy=predict(self.lib,self.truth,self.g)
    def test_exact_global_plane(self):
        c,m=fit_candidate(self.lib,0,0,2,self.x,self.y,self.c,self.cy,1e-12)
        self.assertIsNotNone(c,m);self.assertTrue(m['global_accepted'],m)
        self.assertTrue(m['incidence']['robust_kernel_dim1']);self.assertLess(m['bound']['global_output_bound'],1e-6)
        np.testing.assert_allclose(predict(self.lib,c,self.cells),predict(self.lib,self.truth,self.cells),rtol=0,atol=1e-10)
        self.assertTrue(validate_guard(self.lib,c,0,self.g,self.gy)[0])
    def test_uncertainty_bounds_feasible_planes(self):
        A=design(self.lib,0,self.x);D=design(self.lib,0,self.cells);eps=1e-9
        K,m=kernel(A,self.y,self.x[:,2],4,eps);self.assertIsNotNone(K,m)
        coeff,b=chart_and_bound(A,self.y,self.x[:,2],D,self.cells[:,2],4,eps,self.truth.theta(),self.truth.anchors,K);self.assertIsNotNone(coeff,b)
        rng=np.random.default_rng(9987);accepted=0
        for _ in range(64):
            direction=rng.normal(size=len(self.truth.theta()));scale=1e-5
            for k in range(24):
                pert=Candidate(0,2,self.truth.anchors,(self.truth.theta()+scale*direction).astype('<f8').tobytes(),eps)
                if np.max(abs(predict(self.lib,pert,self.x)-self.y))<=eps:break
                scale/=2
            else:continue
            diff=abs(predict(self.lib,pert,self.cells)-predict(self.lib,self.truth,self.cells));self.assertLessEqual(np.max(diff),b['global_output_bound'])
            for m in b['category_bounds']:
                e=float(np.max(diff[self.cells[:,2]==m['category']]))
                self.assertLessEqual(e,m['directional_output_bound'])
                if m['stacked_output_bound']is not None:self.assertLessEqual(e,m['stacked_output_bound'])
            accepted+=1
        self.assertEqual(accepted,64)
        loose=1e-7;K0,_=kernel(A,self.y,self.x[:,2],4,loose);self.assertIsNotNone(K0)
        bad,r=chart_and_bound(A,self.y,self.x[:,2],D,self.cells[:,2],4,loose,self.truth.theta(),self.truth.anchors,K0);self.assertIsNone(bad);self.assertEqual(r['reason'],'global plane chart/radius uncertainty')
    def test_vectorized_directional_reference(self):
        A=design(self.lib,0,self.x);D=design(self.lib,0,self.cells);eps=1e-9;K,_=kernel(A,self.y,self.x[:,2],4,eps)
        _,dir,_=chart(plane_from_theta(self.truth.theta(),4,self.truth.anchors));x=self.x[:,2]==0;z=self.cells[:,2]==0;beta=self.truth.coefficients()[0]
        a,_=directional_category(A[x],self.y[x]-.5,D[z],beta,eps,K,dir,True,True);b,_=directional_category(A[x],self.y[x]-.5,D[z],beta,eps,K,dir,True,False)
        np.testing.assert_allclose(a,b,rtol=0,atol=1e-12)
    def test_rankone_and_insufficient_plane_refuse(self):
        A=design(self.lib,0,self.x);z=self.x[:,2];t=np.r_[np.random.default_rng(2).normal(size=8)*.04,.3,-.4];line=Line(0,2,(0,1),t.astype('<f8').tobytes(),1e-12)
        K,m=kernel(A,line_predict(self.lib,line,self.x),z,4,1e-12);self.assertIsNone(K,m);self.assertEqual(m['reason'],'no robust one-dimensional incidence kernel')
        K,m=kernel(A[:8],self.y[:8],z[:8],4,1e-8);self.assertIsNone(K,m)
        with self.assertRaises(ValueError):chart(np.eye(5)[:,:3])
    def test_ambiguous_two_planes(self):
        rng=np.random.default_rng(7751);n=4;anchors=(0,1,2);common=rng.normal(size=8)*.05
        t1=np.r_[common,rng.normal(size=4)*.05,.3,.7];t2=np.r_[common,rng.normal(size=4)*.05,.6,-.4]
        B,V,_=matrix(t1,n,2,anchors);P=B[0]+V@B[1:];B,V,_=matrix(t2,n,2,anchors);Q=B[0]+V@B[1:]
        A=[];y=[];z=[]
        for k in range(n):
            M=np.eye(4)if k<2 else np.linalg.svd((P[k]-Q[k]).reshape(1,-1),full_matrices=True)[2][1:]
            A.extend(M);y.extend(.5+M@P[k]);z.extend([k]*len(M))
        A=np.array(A);y=np.array(y);z=np.array(z)
        for t in (t1,t2):
            r,J=pred_jac(t,A,z,n,2,anchors);np.testing.assert_allclose(r,y,atol=1e-12)
        K,m=kernel(A,y,z,n,1e-12);self.assertIsNone(K,m);self.assertEqual(m['reason'],'no robust one-dimensional incidence kernel')
    def test_hodge_dual_exact_normal_plane(self):
        U,_=np.linalg.qr(np.random.default_rng(42).normal(size=(5,5)));p=wedge3(U[:,0],U[:,1],U[:,2]);q=dual3(p);n=wedge(U[:,3],U[:,4]);np.testing.assert_allclose(q,n if q@n>0 else-n,atol=1e-14,rtol=0)
    def test_independent_guard_refusal(self):
        self.assertFalse(validate_guard(self.lib,self.truth,0,self.g,self.gy+.01)[0])
        x=self.cells[~((self.cells[:,0]==0)&(self.cells[:,2]==1))];self.assertFalse(validate_guard(self.lib,self.truth,0,x,predict(self.lib,self.truth,x))[0])
if __name__=='__main__':unittest.main()
