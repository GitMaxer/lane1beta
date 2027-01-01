"""Contracts for reversible local Givens/block geometry and observed fitting."""
import unittest
import numpy as np
from experiments.knowledge_core_unification.blue_operator_engine.local_unitary import (
    LocalUnitary, UnitaryPath, acquire_local_pairs, acquire_local_pairs_witnessed, fit_known_blocks, givens, role_groups, _best_two_matching)


class TestLocalUnitary(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(12601)
        self.x=self.rng.normal(size=(80,32))+1j*self.rng.normal(size=(80,32))
        self.held=self.rng.normal(size=(64,32))+1j*self.rng.normal(size=(64,32))
        self.roles=(12,12,8)
    def pair_op(self):
        groups=[]; mats=[]
        for role in role_groups(self.roles):
            p=self.rng.permutation(role).reshape(-1,2)
            for pair in p:
                groups.append(tuple(sorted(pair)))
                mats.append(givens(self.rng.uniform(.4,1.2),self.rng.uniform(-np.pi,np.pi)))
        return LocalUnitary(tuple(groups),tuple(mats))
    def fit(self,op,max_dof=64):
        y=op.apply(self.x)
        return acquire_local_pairs(self.x[:48],y[:48],self.x[48:],y[48:],self.roles,max_dof=max_dof)
    def test_inverse_gram_and_reference(self):
        a=self.pair_op()
        p=a.apply(self.x)
        np.testing.assert_allclose(p,a.apply(self.x[:,:]),atol=0)
        np.testing.assert_allclose(p,self.x@a.as_dense(),atol=1e-14)
        np.testing.assert_allclose(a.inverse().apply(p),self.x,atol=1e-14)
        np.testing.assert_allclose(p@p.conj().T,self.x@self.x.conj().T,atol=1e-12)
        self.assertEqual(a.dof,64)
        self.assertEqual(a.complex_products,64)
        self.assertEqual(a.complex_additions,32)
        self.assertEqual(a.parameter_nbytes,1280)
        self.assertEqual(a.cache_nbytes,0)
        self.assertTrue(np.shares_memory(a.blocks[0],a.batches[0][1]))
        with self.assertRaises(ValueError):a.blocks[0].setflags(write=True)
    def test_composition_orders_and_inverse(self):
        a,b=self.pair_op(),self.pair_op()
        ab=a.then(b)
        ba=b.then(a)
        y=ab.apply(self.held)
        self.assertEqual(ab.complex_products,128)
        self.assertGreater(np.linalg.norm(y-ba.apply(self.held)),1)
        np.testing.assert_allclose(y,self.held@a.as_dense()@b.as_dense(),atol=1e-14)
        np.testing.assert_allclose(ab.inverse().apply(y),self.held,atol=1e-14)
        np.testing.assert_allclose(ab.then(a).inverse().apply(ab.then(a).apply(self.held)),self.held,atol=1e-14)
    def test_real_interface_role_locality(self):
        a=self.pair_op()
        x=np.ones((3,64))
        y=a.apply_real(x)
        self.assertEqual(y.shape,x.shape)
        # Isometric roles independently preserve their Euclidean norms.
        for start,end in ((0,24),(24,48),(48,64)):
            np.testing.assert_allclose(np.linalg.norm(x[:,start:end],axis=1),np.linalg.norm(y[:,start:end],axis=1),atol=1e-14)
        # Perturb one role: other roles bit-identical.
        z=x.copy();z[:,24:48]*=2
        w=a.apply_real(z)
        np.testing.assert_array_equal(w[:,:24],y[:,:24])
        np.testing.assert_array_equal(w[:,48:],y[:,48:])
    def test_unknown_pair_acquisition(self):
        a=self.pair_op(); b=self.pair_op()
        aq=self.fit(a);bq=self.fit(b)
        self.assertEqual(aq.status,"qualified")
        self.assertEqual(bq.status,"qualified")
        self.assertEqual(set(aq.topology),set(a.groups))
        self.assertEqual(set(bq.topology),set(b.groups))
        np.testing.assert_allclose(aq.operator.then(bq.operator).apply(self.held),a.then(b).apply(self.held),atol=2e-14)
        np.testing.assert_allclose(bq.operator.then(aq.operator).apply(self.held),b.then(a).apply(self.held),atol=2e-14)
    def test_witnessed_weak_pair(self):
        a=self.pair_op()
        mats=tuple(givens(.04,self.rng.uniform(-np.pi,np.pi)) for g in a.groups)
        op=LocalUnitary(a.groups,mats);y=op.apply(self.x)
        q=acquire_local_pairs(self.x[:48],y[:48],self.x[48:],y[48:],self.roles)
        self.assertEqual(q.status,"ambiguous")
        p=acquire_local_pairs_witnessed(self.x[:48],y[:48],self.x[48:],y[48:],self.roles)
        self.assertEqual(p.status,"qualified")
        self.assertEqual(set(p.topology),set(op.groups))
        np.testing.assert_allclose(p.operator.apply(self.held),op.apply(self.held),atol=2e-14)
        # Exact identity topology remains unidentified even at zero noise.
        r=acquire_local_pairs_witnessed(self.x[:48],self.x[:48],self.x[48:],self.x[48:],self.roles)
        self.assertIsNone(r.operator)

    def test_decline_identity_ambiguous_pairing(self):
        fit=acquire_local_pairs(self.x[:48],self.x[:48],self.x[48:],self.x[48:],self.roles)
        self.assertEqual(fit.status,"ambiguous")
        self.assertIsNone(fit.operator)
    def test_budget_and_rank_refuse(self):
        a=self.pair_op()
        self.assertEqual(self.fit(a,63).status,"budget_refused")
        y=a.apply(self.x)
        q=fit_known_blocks(self.x[:16],y[:16],self.x[48:],y[48:],(tuple(range(32)),))
        self.assertEqual(q.status,"rank_refused")
        q2=fit_known_blocks(self.x[:48],y[:48],self.x[48:],y[48:],role_groups(self.roles),max_dof=64)
        self.assertEqual(q2.status,"budget_refused")
    def test_dense_fit_and_cal_gate(self):
        a=self.pair_op(); y=a.apply(self.x)
        f=fit_known_blocks(self.x[:48],y[:48],self.x[48:],y[48:],role_groups(self.roles))
        self.assertEqual(f.status,"qualified")
        np.testing.assert_allclose(f.operator.apply(self.held),a.apply(self.held),atol=1e-14)
        q=fit_known_blocks(self.x[:48],y[:48],self.x[48:],-y[48:],role_groups(self.roles))
        self.assertEqual(q.status,"calibration_refused")
        self.assertIsNone(q.operator)
    def test_duplicate_source_forbidden(self):
        a=self.pair_op();y=a.apply(self.x)
        with self.assertRaises(ValueError):
            acquire_local_pairs(self.x[:48],y[:48],self.x[20:40],y[20:40],self.roles)
    def test_invalid_units(self):
        with self.assertRaises(ValueError):LocalUnitary(((0,1),),(np.ones((2,2)),))
        with self.assertRaises(ValueError):LocalUnitary(((0,1),(1,2)),(np.eye(2),np.eye(2)))
        with self.assertRaises(ValueError):givens(1,np.inf)
    def test_exact_matching_runnerup(self):
        c=np.array([[np.inf,0,2,4],[np.inf,np.inf,4,2],[np.inf,np.inf,np.inf,0],[np.inf,np.inf,np.inf,np.inf]],float)
        m=_best_two_matching(c)
        self.assertEqual(m[0],(0.,((0,1),(2,3))))
        self.assertEqual(m[1],(4.,((0,2),(1,3))))


if __name__=="__main__":unittest.main()
