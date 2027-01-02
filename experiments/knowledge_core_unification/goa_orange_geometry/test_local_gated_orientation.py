import unittest
import numpy as np
from .local_gated_orientation import (fit_gate,source_energy,local_initial,local_objective,fit_orientation,reduced_rank,squash)


class LocalGatedOrientationTest(unittest.TestCase):
    def fixture(self):
        rng=np.random.default_rng(42);x=rng.random((90,12));g=np.repeat([1,2,3],30)
        alpha=fit_gate(x,g)(x);y=x@rng.normal(size=(12,6))*.3+(alpha*(x[:,0]-.5))[:,None]*rng.normal(size=6)
        return x,y,g

    def test_exact_gate_metadata_and_same_map_budget(self):
        x,y,g=self.fixture();gate=fit_gate(x,g)
        self.assertTrue(np.all((gate(x)>0)&(gate(x)<1)))
        for mode in ('global','static_rank4','gated_role','gated_energy','local','piecewise'):
            m,s=fit_orientation(x,y,g,mode,.02,42)
            self.assertEqual(m.map_coefficients,144 if mode=='piecewise'else 72)
            self.assertEqual(m.nbytes,1504 if mode=='piecewise'else 928)
            self.assertEqual(m.predict(x).shape,(90,6))
            self.assertTrue(np.isfinite(m.predict(x)).all())
            if mode=='local':
                self.assertTrue(all(z<1 for z in m.residual_norms))
                self.assertTrue(np.isfinite(m.predict(x,'reverse')).all())
                self.assertTrue(np.isfinite(m.predict(x,'base')).all())
        with self.assertRaises(ValueError):source_energy(np.zeros((1,18)))

    def test_analytic_local_gradient(self):
        rng=np.random.default_rng(18);z=rng.normal(size=(20,12));v=rng.normal(size=(20,6));w=np.ones(20)/20;a=rng.random(20)
        theta=local_initial(z,v,w,a,.02)+rng.normal(size=78)*.01
        val,gr=local_objective(theta,z,v,w,a,.02)
        approx=[]
        for i in range(len(theta)):
            delta=np.zeros(len(theta));delta[i]=1e-6
            approx.append((local_objective(theta+delta,z,v,w,a,.02)[0]-local_objective(theta-delta,z,v,w,a,.02)[0])/2e-6)
        np.testing.assert_allclose(gr,approx,atol=2e-7,rtol=2e-5)
        self.assertLess(np.linalg.norm(squash(np.ones(12)*10)),1)

    def test_reduced_rank_full_equivalence(self):
        rng=np.random.default_rng(18);z=rng.normal(size=(50,12));v=rng.normal(size=(50,6));w=np.ones(50)/50;ridge=.1
        U,V=reduced_rank(z,v,w,ridge,6)
        W=np.linalg.solve((z*w[:,None]).T@z+ridge*np.eye(12),(z*w[:,None]).T@v)
        np.testing.assert_allclose(U@V,W,rtol=1e-10,atol=1e-10)
        U,V=reduced_rank(z,v,w,ridge,4)
        self.assertEqual(np.linalg.matrix_rank(U@V),4)

    def test_gate_independent_of_target_labels(self):
        x,y,g=self.fixture();m,_=fit_orientation(x,y,g,'global',.02)
        n,_=fit_orientation(x,y[:,::-1]*10,g,'global',.02)
        self.assertEqual(m.gate,n.gate)
        np.testing.assert_array_equal(m.gate(x),n.gate(x))

    def test_explicit_gate_teacher_held_actor_capacity(self):
        # Controlled algebraic teacher, not fitted human-motion semantic data.
        rng=np.random.default_rng(2027);x=rng.random((180,12));g=np.repeat(np.arange(6),30);t=g<4
        z=(x-x[t].mean(0))/x[t].std(0);a=fit_gate(x[t],g[t])(x)
        u=rng.normal(size=12);u/=np.linalg.norm(u);v=rng.normal(size=6);v/=np.linalg.norm(v)
        U=rng.normal(size=(12,2))*.7;V=rng.normal(size=(2,6))*.7
        y=z@U@V+(.5*(2*a-1)*(z@u))[:,None]*v
        m,st=fit_orientation(x[t],y[t],g[t],'local',.002,42)
        plain,_=fit_orientation(x[t],y[t],g[t],'global',.002,42)
        self.assertTrue(st['converged'])
        self.assertLess(np.mean((m.predict(x[~t])-y[~t])**2),.1*np.mean((plain.predict(x[~t])-y[~t])**2))
