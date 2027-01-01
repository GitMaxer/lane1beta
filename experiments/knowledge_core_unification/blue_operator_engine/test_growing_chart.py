import unittest
import numpy as np
from .adaptive_chart_blocks import acquire_variable_chart
from .growing_chart import GrowingChart,acquire_growth,compile_grown_path
from .local_unitary import LocalUnitary,role_groups,givens
from .benchmark_local_unitary import random_unitary
from .learn_phase import row_keys,relative_error
from .phasors import pack_complex,unpack_real

class GrowingChartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rng=np.random.default_rng(4113);cls.n=12;cls.q=random_unitary(cls.rng,cls.n);cls.g0=role_groups((2,)*6)
        cls.f={};cls.c={};cls.truth={}
        for k in ('A','B','C','D'):
            w=cls.law(cls.g0);cls.truth[k]=w;cls.f[k],cls.c[k]=cls.pairs(w)
        m=acquire_variable_chart(cls.f,cls.c,max_block=6,operator_budget=50).model
        cls.root=GrowingChart.from_chart(m,{v for x,_ in list(cls.f.values())+list(cls.c.values())for v in row_keys(x)})
        cls.g1=((0,1,6,7),(2,3,4,5,8,9),(10,11));cls.w=cls.law(cls.g1);cls.p=cls.pairs(cls.w)
    @classmethod
    def law(cls,g):return cls.q@LocalUnitary(g,tuple(random_unitary(cls.rng,len(a))for a in g)).as_dense()@cls.q.conj().T
    @classmethod
    def pairs(cls,w):
        x=cls.rng.normal(size=(80,cls.n))+1j*cls.rng.normal(size=(80,cls.n));c=cls.rng.normal(size=(48,cls.n))+1j*cls.rng.normal(size=(48,cls.n));return (x,x@w),(c,c@w)
    def grow(self):
        a=acquire_growth(self.root,'E',*self.p,max_block=6,operator_budget=60)
        self.assertTrue(a.accepted,a.status);return a.chart

    def test_exact_lift_and_prior_paths(self):
        b=self.grow();h=self.rng.normal(size=(9,self.n))+1j*self.rng.normal(size=(9,self.n));self.assertIs(b.basis,self.root.basis)
        self.assertEqual(sorted(map(len,b.groups)),[2,4,6]);self.assertTrue(all(x is y for x,y in zip(self.root.local,b.local)))
        for k in self.root.names:
            np.testing.assert_array_equal(b.lift(k).as_dense(),self.root.local[self.root.names.index(k)].as_dense())
            np.testing.assert_array_equal(b.dense_equivalent(k),self.root.dense_equivalent(k))
        p=('A','B','A','D');np.testing.assert_array_equal(b.apply_path(h,p),self.root.apply_path(h,p))
        z=b.apply_path(h,('E','B'));self.assertLess(relative_error(h@self.w@self.truth['B'],z),1e-10)
        self.assertLess(relative_error(h,b.apply_path(z,('E','B'),inverse=True)),1e-10)
        self.assertLess(relative_error(z,unpack_real(b.apply_real(pack_complex(h),('E','B')))),1e-10)

    def test_fused_path_keeps_numeric_geometry(self):
        a=self.grow();p=('A','E','D','E');h=self.rng.normal(size=(4,self.n))+1j*self.rng.normal(size=(4,self.n));f=compile_grown_path(a,p);y=a.apply_path(h,p)
        self.assertLess(relative_error(y,f.apply(h)),1e-10);self.assertLess(relative_error(h,f.apply(y,inverse=True)),1e-10)
        self.assertLess(a.parameter_nbytes,a.dense_reference_nbytes)

    def test_budget_refused_returns_same_instance(self):
        a=acquire_growth(self.root,'E',*self.p,max_block=6,operator_budget=60,bank_byte_budget=self.root.parameter_nbytes+1)
        self.assertEqual(a.status,'budget_refused');self.assertIs(a.chart,self.root)

    def test_fit_only_bridge_refused_not_used_for_mutation(self):
        fit,cal=self.p;cc=(cal[0],cal[0]);a=acquire_growth(self.root,'E',fit,cc,max_block=6,operator_budget=60)
        self.assertFalse(a.accepted);self.assertIs(a.chart,self.root);self.assertGreater(a.diagnostics['merge_count'],0)
        b=acquire_growth(self.root,'E',fit,cal,max_block=6,operator_budget=60)
        self.assertEqual(a.diagnostics['proposed_groups'],b.diagnostics['proposed_groups'])

    def test_source_overlap_refused(self):
        with self.assertRaises(ValueError):acquire_growth(self.root,'E',self.f['A'],self.p[1],max_block=6)
        a=self.grow()
        with self.assertRaises(ValueError):acquire_growth(a,'F',*self.p,max_block=6)

    def test_invalid_budget_threshold_refused(self):
        with self.assertRaises(ValueError):acquire_growth(self.root,'E',*self.p,max_cal_error=float('nan'))
        with self.assertRaises(ValueError):acquire_growth(self.root,'E',*self.p,operator_budget=True)
        with self.assertRaises(ValueError):acquire_growth(self.root,'E',*self.p,max_fit_leak=-1.)

    def test_valid_local_append_does_not_merge(self):
        w=self.law(self.g0);a=acquire_growth(self.root,'E',*self.pairs(w),max_block=6,operator_budget=60)
        self.assertTrue(a.accepted,a.status);self.assertEqual(a.chart.groups,self.root.groups)
        self.assertEqual(a.diagnostics['merge_count'],0)

if __name__=='__main__':unittest.main()
