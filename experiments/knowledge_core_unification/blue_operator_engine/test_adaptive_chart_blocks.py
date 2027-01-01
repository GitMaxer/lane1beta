import unittest
import numpy as np
from .adaptive_chart_blocks import acquire_variable_chart,compile_variable_path
from .benchmark_local_unitary import random_unitary
from .local_unitary import LocalUnitary,role_groups
from .learn_phase import relative_error

class VariableBlockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        r=np.random.default_rng(4331); cls.rng=r;n=12;cls.n=n
        q=random_unitary(r,n);cls.q=q;cls.groups=role_groups((1,2,3,6));cls.bank={}
        x=r.normal(size=(80,n))+1j*r.normal(size=(80,n));c=r.normal(size=(48,n))+1j*r.normal(size=(48,n))
        for k in ('A','B','C','D'):
            op=LocalUnitary(cls.groups,tuple(random_unitary(r,len(g))for g in cls.groups));cls.bank[k]=q@op.as_dense()@q.conj().T
        cls.f={k:(x,x@w)for k,w in cls.bank.items()};cls.c={k:(c,c@w)for k,w in cls.bank.items()};cls.model=acquire_variable_chart(cls.f,cls.c,max_block=6,operator_budget=50).model

    def test_exact_unknown_mixed_chart(self):
        m=self.model;self.assertIsNotNone(m);self.assertEqual(sorted(len(g)for g in m.local[0].groups),[1,2,3,6])
        z=self.rng.normal(size=(9,self.n))+1j*self.rng.normal(size=(9,self.n));p=('A','B','D','C')
        t=z.copy()
        for k in p:t=t@self.bank[k]
        got=m.apply_path(z,p);self.assertLess(relative_error(t,got),1e-10)
        self.assertLess(relative_error(z,m.apply_path(got,p,inverse=True)),1e-10)
        self.assertLess(relative_error(z@z.conj().T,got@got.conj().T),1e-10)
        self.assertGreater(relative_error(m.apply_path(z,('A','B')),m.apply_path(z,('B','A'))),.1)

    def test_compiled_path_exact_inverse_and_storage(self):
        m=self.model;z=self.rng.normal(size=(2,self.n))+1j*self.rng.normal(size=(2,self.n));p=('D','B','D','A');c=compile_variable_path(m,p)
        got=m.apply_path(z,p);self.assertLess(relative_error(got,c.apply(z)),1e-10)
        self.assertLess(relative_error(got,c.apply_checked(z)),1e-10)
        self.assertLess(relative_error(z,c.apply_checked(got,inverse=True)),1e-10)
        self.assertLess(relative_error(got[0],c.apply_checked(z[0])),1e-10)
        with self.assertRaises(ValueError):c.apply_checked(np.ones((4,3)))
        self.assertLess(relative_error(z,c.apply(got,inverse=True)),1e-10)
        self.assertEqual(c.additional_bytes,m.local[0].parameter_nbytes)
        self.assertLess(m.parameter_nbytes,m.dense_reference_nbytes)

    def test_budget_refusal(self):
        a=acquire_variable_chart(self.f,self.c,max_block=6,operator_budget=12)
        self.assertIsNone(a.model)
        self.assertIsNone(acquire_variable_chart(self.f,self.c,max_block=6,operator_budget=50,bank_byte_budget=1).model)

    def test_fit_cal_overlap_refusal(self):
        with self.assertRaises(ValueError):acquire_variable_chart(self.f,self.f,max_block=6)

    def test_commuting_refused(self):
        r=self.rng;q=self.q; x=self.f['A'][0];c=self.c['A'][0];w={k:q@np.diag(np.exp(1j*r.uniform(-np.pi,np.pi,self.n)))@q.conj().T for k in self.bank}
        a=acquire_variable_chart({k:(x,x@v)for k,v in w.items()},{k:(c,c@v)for k,v in w.items()},max_block=6)
        self.assertEqual(a.status,'fit_commutative_refused')

    def test_cal_selects_no_topology(self):
        wrong={k:(x,x@self.bank['A'])for k,(x,y)in self.c.items()}
        a=acquire_variable_chart(self.f,wrong,max_block=6,operator_budget=50)
        b=acquire_variable_chart(self.f,self.c,max_block=6,operator_budget=50)
        self.assertIsNone(a.model);self.assertEqual(a.diagnostics['fit_group_coords'],b.diagnostics['fit_group_coords'])
        self.assertEqual(a.diagnostics['chosen_family'],b.diagnostics['chosen_family'])

if __name__=='__main__':unittest.main()
