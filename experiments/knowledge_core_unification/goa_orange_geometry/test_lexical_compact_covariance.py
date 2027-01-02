import unittest
import numpy as np
from .lexical_compact_covariance import *

class TestLexicalCompactCovariance(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(42);self.D=r.uniform(.2,1.3,DIM);self.U=r.normal(size=(DIM,3))*.16
        self.C=np.diag(self.D)+self.U@self.U.T;self.x=r.normal(size=(37,DIM))
    def test_exact_woodbury(self):
        p=prepared(self.D,self.U,'fa_em')
        self.assertEqual(p.nbytes,4096);self.assertEqual(p.rank,3)
        inv=np.linalg.inv(self.C)
        np.testing.assert_allclose(p.dense(),inv,rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(p.distance(self.x),np.einsum('nd,de,ne->n',self.x,inv,self.x),rtol=1e-12,atol=1e-12)
        self.assertGreater(np.linalg.eigvalsh(p.dense()).min(),0.)
    def test_prepared_score(self):
        p=prepared(self.D,self.U,'fa_em');q=np.arange(20);c=np.array([[(i+j)%37 for j in range(4)]for i in q])
        a=score_prepared(p.prepare(self.x),q,c)
        d=self.x[q,None]-self.x[c];b=-np.einsum('nkd,de,nke->nk',d,p.dense(),d)
        np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-12)
    def test_positive_group_covariance(self):
        d=self.x;y=np.zeros_like(d);g=np.r_[np.ones(17,int),np.full(20,2)]
        C=residual_covariance(d,y,g)
        C0=.5*(d[:17].T@d[:17]/17+d[17:].T@d[17:]/20)
        np.testing.assert_allclose(C,C0,atol=1e-14)
        C1=residual_covariance(np.r_[d,d[:17]],np.r_[y,y[:17]],np.r_[g,g[:17]])
        np.testing.assert_allclose(C,C1,atol=1e-14)
    def test_budgets_and_controls(self):
        for rank in (0,1,3,7):
            modes=('diag',)if rank==0 else MODES[1:]
            for mode in modes:
                p,f=fit_covariance(self.C,mode,rank,.1,7)
                self.assertEqual(p.nbytes,1024*(1+rank))
                self.assertTrue(np.all(p.distance(self.x)>=0))
                self.assertTrue(np.isfinite(f['regularized_objective']))
                self.assertLess(f['correction_norm'],1.)
    def test_em_improves_source_objective(self):
        d,u,stat=em_fit(self.C,3,.01,7)
        self.assertLessEqual(stat['regularized_best_objective'],stat['regularized_start_objective']+1e-10)
        self.assertTrue(np.all(d>=.01))
        self.assertTrue(np.all(np.diff(stat['history'])<=1e-8))
        self.assertLess(objective(d,u,self.C),objective(np.diag(self.C),np.empty((DIM,0)),self.C))
    def test_full_positive_inverse(self):
        S,f=regularized(self.C,.1);p,rec=full_precision(self.C,.1)
        np.testing.assert_allclose(p@p.T,np.linalg.inv(S),rtol=1e-12,atol=1e-12)
        self.assertAlmostEqual(rec['regularized_objective'],(np.linalg.slogdet(S)[1]+DIM)/DIM)
    def test_invalid(self):
        with self.assertRaises(ValueError):fit_covariance(self.C,'diag',1,.1)
        with self.assertRaises(ValueError):fit_covariance(self.C,'fa_em',0,.1)
        with self.assertRaises(ValueError):regularized(-self.C,.1)
        with self.assertRaises(ValueError):Precision('fa_em',np.ones(DIM),np.ones((DIM,1)))
