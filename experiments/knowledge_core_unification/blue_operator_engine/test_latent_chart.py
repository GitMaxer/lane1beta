"""Contract tests for shared-chart geometry and source-disjoint qualification."""
import unittest
import numpy as np
from experiments.knowledge_core_unification.blue_operator_engine.latent_chart import LatentChart, acquire_latent_chart
from experiments.knowledge_core_unification.blue_operator_engine.local_unitary import LocalUnitary, givens
from experiments.knowledge_core_unification.blue_operator_engine.benchmark_local_unitary import random_unitary


class TestLatentChart(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(12801); self.n=32
        self.q=random_unitary(self.rng,self.n)
        self.groups=tuple((i,i+1)for i in range(0,self.n,2))
        self.x=self.rng.normal(size=(64,self.n))+1j*self.rng.normal(size=(64,self.n))
        self.c=self.rng.normal(size=(32,self.n))+1j*self.rng.normal(size=(32,self.n))
        self.h=self.rng.normal(size=(16,self.n))+1j*self.rng.normal(size=(16,self.n))

    def bank(self,m=3):
        ops=[]
        for _ in range(m):
            bs=[]
            for g in self.groups:
                bs.append(givens(self.rng.uniform(.4,1.1),self.rng.uniform(-np.pi,np.pi)))
            op=LocalUnitary(self.groups,tuple(bs)).as_dense()
            ops.append(self.q@op@self.q.conj().T)
        return {str(i):a for i,a in enumerate(ops)}

    def rows(self,bank):
        return {k:(self.x,self.x@w)for k,w in bank.items()},{k:(self.c,self.c@w)for k,w in bank.items()}

    def test_exact_hidden_chart(self):
        bank=self.bank()
        f,c=self.rows(bank)
        r=acquire_latent_chart(f,c,seed=3)
        self.assertEqual(r.status,"qualified")
        self.assertLess(r.fit_leak,1e-20)
        model=r.model
        p=("0","2","1")
        truth=self.h@bank["0"]@bank["2"]@bank["1"]
        pred=model.apply_path(self.h,p)
        np.testing.assert_allclose(pred,truth,atol=2e-12)
        np.testing.assert_allclose(model.apply_path(pred,p,inverse=True),self.h,atol=2e-12)
        np.testing.assert_allclose(pred@pred.conj().T,self.h@self.h.conj().T,atol=1e-10)
        self.assertEqual(model.products(p),2*32**2+3*64)
        self.assertLess(model.parameter_nbytes,model.dense_reference_nbytes)
        with self.assertRaises(ValueError):model.basis.setflags(write=True)
        for name,w in bank.items():
            np.testing.assert_allclose(model.dense_equivalent(name),w,atol=1e-12)

    def test_fused_path_parity(self):
        f,c=self.rows(self.bank());m=acquire_latent_chart(f,c,seed=5).model
        path=("0","2","1","0","2")
        pred=m.apply_path(self.h,path)
        q=m.apply_path_fused(self.h,path)
        compiled=m.compile_path(path)
        np.testing.assert_allclose(q,pred,atol=2e-13)
        np.testing.assert_allclose(compiled.apply(self.h),pred,atol=2e-13)
        np.testing.assert_allclose(compiled.apply(pred,inverse=True),self.h,atol=2e-13)
        self.assertEqual(compiled.additional_bytes,1024)
        self.assertEqual(m.fused_products(path),2*1024+64+4*128)

    def test_commuting_refusal(self):
        w={}
        for i in range(3):
            p=np.exp(1j*self.rng.uniform(-np.pi,np.pi,self.n))
            w[str(i)]=self.q@np.diag(p)@self.q.conj().T
        f,c=self.rows(w);r=acquire_latent_chart(f,c)
        self.assertEqual(r.status,"commutative_refused")
        self.assertIsNone(r.model)

    def test_noise_commutation_witness(self):
        from experiments.knowledge_core_unification.blue_operator_engine.benchmark_latent_chart import world,rows_for
        rng=np.random.default_rng(12809)
        bank,q,g=world(rng,"shared_commuting")
        f,c=rows_for(rng,bank,self.x,self.c,.15)
        result=acquire_latent_chart(f,c,seed=12809)
        self.assertEqual(result.status,"commutator_witness_refused")
        self.assertIsNone(result.model)
        self.assertLess(result.commutator_alignment,.2)

    def test_unrelated_dense_refusal(self):
        w={str(i):random_unitary(self.rng,self.n)for i in range(3)}
        f,c=self.rows(w);r=acquire_latent_chart(f,c)
        self.assertEqual(r.status,"fit_topology_refused")
        self.assertIsNone(r.model)

    def test_cal_invalid(self):
        bank=self.bank();f,c=self.rows(bank)
        c["0"]=(self.c,-self.c@bank["0"])
        r=acquire_latent_chart(f,c)
        self.assertIn(r.status,("calibration_refused","commutator_witness_refused"))
        self.assertIsNone(r.model)

    def test_fit_cal_support_guard(self):
        f,c=self.rows(self.bank())
        name=next(iter(f))
        with self.assertRaises(ValueError):
            acquire_latent_chart(f,{**c,name:f[name]})
        too_few={k:(x[:12],y[:12])for k,(x,y)in f.items()}
        self.assertEqual(acquire_latent_chart(too_few,c).status,"rank_refused")

    def test_real_and_path_contract(self):
        f,c=self.rows(self.bank());m=acquire_latent_chart(f,c).model
        r=np.stack((self.h.real,self.h.imag),axis=-1).reshape(len(self.h),64)
        out=m.apply_real(r,("1","2"))
        self.assertEqual(r.shape,out.shape)
        np.testing.assert_allclose(m.apply_real(out,("1","2"),True),r,atol=2e-12)
        with self.assertRaises(ValueError):m.apply_path(self.h,())
        with self.assertRaises(ValueError):m.apply_path(self.h,("unknown",))

if __name__=="__main__":unittest.main()
