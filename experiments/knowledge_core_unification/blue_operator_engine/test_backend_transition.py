import unittest
import numpy as np
from .backend_transition import BackendPolicy,BatchGeometry,BatchBudget,context,prior,analytic,POLICIES
from .tensor_sketch import TensorSketch

class BackendTransitionTests(unittest.TestCase):
    def make(self,kind='typed',w=64,p=24,q=16,n=3):
        return BatchGeometry(kind,tuple(TensorSketch.create(p,q,w,j+10)for j in range(n)))
    def test_strict_pin_never_substitute(self):
        geom=self.make();x=np.arange(24.)/24;y=np.arange(16.)/16
        with self.assertRaises(ValueError):BackendPolicy('adaptive')
        with self.assertRaises(ValueError):BackendPolicy('adaptive',strict_backend='dense')
        p=BackendPolicy('prior',strict_backend='direct');r=p.execute(geom,x,y)
        self.assertEqual(r.backend,'direct');self.assertEqual(p.updates,0)
        self.assertEqual([v.tobytes()for v in r.values],[v.tobytes()for v in geom.bind(x,y,'direct')])
    def test_all_tolerance_paths_exact_math(self):
        geom=self.make();x=np.arange(24.)/24;y=np.arange(16.)/16;ref=[o.bind(x,y,'outer')for o in geom.operators]
        for mode in POLICIES:
            p=BackendPolicy(mode,allow_mathematical=True)
            for i in range(24):
                out=p.execute(geom,x,y)
                for a,b in zip(out.values,ref):np.testing.assert_allclose(a,b,rtol=0,atol=1e-12*max(1,np.sum(abs(x))*np.sum(abs(y))))
            self.assertLessEqual(p.explorations,24//16)
    def test_actual_single_execution_and_bounded_feedback(self):
        p=BackendPolicy('adaptive',allow_mathematical=True,max_contexts=2,explore_every=8)
        for i in range(24):
            geom=self.make(w=(32,64,256,512)[i%4]);x=np.arange(24.)/24;y=np.arange(16.)/16
            r=p.execute(geom,x,y);self.assertEqual(r.measured_update_key,r.feature_key);self.assertLessEqual(p.contexts,2)
        self.assertEqual((p.calls,p.updates,p.explorations),(24,24,3));self.assertGreater(p.evictions,0)
    def test_binary_zero_and_no_approximate_fft(self):
        geom=self.make(kind='physical_binary',p=128,q=128);x=np.zeros(128);y=np.ones(128)
        p=BackendPolicy('adaptive',allow_mathematical=True)
        for i in range(17):
            a=p.execute(geom,x,y);self.assertEqual(a.backend in ('dense','event','direct'),True);self.assertTrue(all(np.array_equal(v,np.zeros(64))for v in a.values))
        self.assertEqual(p.explorations,0)
        with self.assertRaises(ValueError):BackendPolicy('prior',strict_backend='fft').execute(geom,x,y)
        with self.assertRaises(ValueError):p.execute(geom,x+.5,y)
        self.assertEqual(p.calls,17)
    def test_conservative_budget_rejects_before_execution(self):
        o=TensorSketch.create(24,16,64,1)
        with self.assertRaises(ValueError):BatchGeometry('typed',(o,o),BatchBudget(max_pages=1))
        with self.assertRaises(ValueError):BatchGeometry('typed',(o,),BatchBudget(max_products=10))
    def test_fit_chosen_and_sham_uses_past_context(self):
        g=self.make();x=np.ones(24);y=np.ones(16);k,*_=context(g,x,y,False);fit={k:{'dense':5.,'event':3.,'direct':6.,'fft':4.},('typed',64):{'dense':5.,'event':3.,'direct':6.,'fft':4.}}
        p=BackendPolicy('fit_support',fit,allow_mathematical=True);self.assertEqual(p.execute(g,x,y).backend,'event')
        q=BackendPolicy('shuffled',fit,allow_mathematical=True);a=q.execute(g,x,y);g2=self.make(w=256);b=q.execute(g2,x,y)
        self.assertEqual(a.measured_update_key,a.feature_key);self.assertEqual(b.measured_update_key,a.feature_key);self.assertNotEqual(b.feature_key,b.measured_update_key)
if __name__=='__main__':unittest.main()
