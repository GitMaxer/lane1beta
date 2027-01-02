"""Empirical descriptor invariance and independent participant-fit guards."""
import unittest
import numpy as np

from .wisdm_interspace import descriptor,N
from .benchmark_wisdm_interspace import weights,shuffle,grouped_select,context_residual_select,fit,evaluate,D


class WisdmTests(unittest.TestCase):
    def test_invariant_descriptor_under_common_axis_rotation(self):
        rng=np.random.default_rng(42)
        x=rng.normal(size=(N,6))*.3
        x[:,:3]+=np.array([.5,.4,.7])
        r,_=np.linalg.qr(rng.normal(size=(3,3)))
        y=np.c_[x[:,:3]@r,x[:,3:]@r]
        a,b=descriptor(x),descriptor(y)
        np.testing.assert_allclose(a["invariant"],b["invariant"],atol=2e-15,rtol=0)
        self.assertFalse(np.allclose(a["raw"],b["raw"]))
        self.assertIsNone(descriptor(np.zeros((N,6))))

    def test_group_weights_and_shuffle_control(self):
        groups=np.array([1,1,1,2,3,3])
        w=weights(groups)
        for g in set(groups):
            self.assertAlmostEqual(float(np.sum(w[groups==g])),1/3)
        v=np.arange(12.).reshape(6,2)
        b=np.array(["a","a","a","b","b","b"])
        s=shuffle(v,b,1)
        for k in set(b):
            self.assertEqual(sorted(map(tuple,s[b==k])),sorted(map(tuple,v[b==k])))

    def test_grouped_ridge_matches_exact_fit(self):
        rng=np.random.default_rng(7)
        X=rng.normal(size=(80,4));G=np.repeat(np.arange(20),4)
        M=rng.normal(size=(4,3));t=rng.normal(size=3)
        Y=X@M+t
        w,b,f=grouped_select(X,Y,G)
        self.assertEqual(f,0.)
        np.testing.assert_allclose(w,M,atol=1e-13)
        np.testing.assert_allclose(b,t,atol=1e-13)

    def test_context_local_origins_shared_residual(self):
        rng=np.random.default_rng(42)
        G=np.repeat(np.arange(16),3);A=np.tile(np.array(["a","b","c"]),16)
        X=rng.normal(size=(len(G),3));M=rng.normal(size=(3,3))
        offsets={"a":np.array([2.,0,1.]),"b":np.array([-2.,1,1.]),"c":np.array([0.,-1,2.])}
        Y=X@M+np.asarray([offsets[k]for k in A])
        models,b=context_residual_select(X,Y,A,G)
        for k,m in models.items():
            np.testing.assert_allclose(m.predict(X[A==k]),Y[A==k],atol=1e-12)
            self.assertEqual(m.fraction,0.)
        self.assertEqual(b,96+3*2*3*8)

    def test_gate_requires_independent_cal_groups_and_all_errors(self):
        rng=np.random.default_rng(19)
        x=rng.normal(size=(20,D));y=x.copy();g=np.arange(20)
        m=fit("identity",x,y,g)
        vx=x[:8];vy=vx.copy();hx=x[8:];hy=hx.copy()
        q=evaluate(m,"known_activity","identity","A",hx,hy,vx,vy,
                   g[:8],g[8:],hx,hy)
        self.assertEqual(q["thresholds"]["1.0"]["correct"],len(hx))
        r=evaluate(m,"known_activity","identity","A",hx,hy,vx,vy,
                   np.repeat(0,len(vx)),g[8:],hx,hy)
        self.assertFalse(r["thresholds"]["1.0"]["qualified"])
        vy[0]+=3
        r=evaluate(m,"known_activity","identity","A",hx,hy,vx,vy,
                   g[:8],g[8:],hx,hy)
        self.assertFalse(r["thresholds"]["2.0"]["qualified"])


if __name__=="__main__":
    unittest.main()
