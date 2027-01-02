import unittest
import numpy as np
from .observed_age_effect_geometry import *

class TestObservedAgeEffectGeometry(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(42);self.q=r.normal(size=(11,D));self.b=r.normal(size=(15,D));self.dx=self.q[:,None]-self.b[None,:];self.d2=self.dx**2
        self.r=r.normal(size=15);self.y=r.normal(size=11);self.t=r.uniform(.2,2,11);self.g=r.uniform(0,1,11);self.w=np.full(11,1/11);self.allowed=np.ones((11,15),bool);self.allowed[:3,:2]=False
    def test_analytic_gradient(self):
        r=np.random.default_rng(7)
        for mode in ('diag','rank1','hard','soft','full'):
            theta=r.normal(scale=.1,size=nparams(mode));args=(mode,self.g,self.dx,self.d2,self.allowed,self.r,self.y,self.t,self.w,1.,1.5,.01)
            _,g=metric_objective(theta,*args);fd=[]
            for j in range(len(theta)):
                d=np.zeros_like(theta);d[j]=1e-6
                fd.append((metric_objective(theta+d,*args)[0]-metric_objective(theta-d,*args)[0])/2e-6)
            np.testing.assert_allclose(g,fd,rtol=3e-5,atol=2e-7,err_msg=mode)
    def test_positive_metric_and_same_budget(self):
        r=np.random.default_rng(8)
        for mode in METRICS:
            theta=r.normal(scale=.2,size=nparams(mode));v=distance(self.dx,self.d2,theta,mode,self.g)
            self.assertTrue(np.all(v>=0))
            p=kernel(v,1.,self.allowed);np.testing.assert_allclose(p.sum(1),1.);self.assertTrue(np.all(p[~self.allowed]==0))
        self.assertEqual(nparams('rank1'),nparams('hard'));self.assertEqual(nparams('soft'),20)
    def test_hard_protection(self):
        r=np.random.default_rng(1);theta=r.normal(scale=.1,size=20);v=theta.copy();v[10:]+=.2
        age=np.r_[np.full(5,14),np.full(6,56)];g=task_gate(age,'hard')
        a=distance(self.dx,self.d2,theta,'hard',g);b=distance(self.dx,self.d2,v,'hard',g)
        np.testing.assert_array_equal(a[:5],b[:5]);self.assertTrue(np.any(a[5:]!=b[5:]))
    def test_independent_support_guard(self):
        with self.assertRaises(ValueError):kernel(self.d2.sum(2),1.,np.zeros_like(self.allowed))
    def test_known_task_gate(self):
        a=np.array([7,28,56,100]);np.testing.assert_array_equal(task_gate(a,'hard'),[0,0,1,1])
        self.assertTrue(np.all(np.diff(task_gate(a,'soft'))>0))
    def test_raw_design_coefficients(self):
        age=np.full(len(self.q),56)
        self.assertEqual(design(self.q,age,'raw_ridge').shape,(11,11))
        self.assertEqual(design(self.q,age,'hard_ridge').shape,(11,22))
        self.assertEqual(design(self.q,age,'quadratic_ridge').shape,(11,66))
