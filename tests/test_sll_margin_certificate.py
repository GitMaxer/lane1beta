"""Synthetic independent mathematical tests; no Flat, checkpoint or GPU."""
import unittest
import numpy as np
from tools.probes.sll_margin_certificate import margin_infeasibility_witness as certify


class MarginCertificateTests(unittest.TestCase):
    def test_joint_collision_not_visible_to_single_constraints(self):
        x = np.array([[1., 0.], [1., 0.]])
        w = np.zeros((2, 2))
        for p, y, z in (([0], [0], [1]), ([1], [1], [0])):
            self.assertEqual(certify(x, w, p, y, z, .1, radius=1)['status'], 'INCONCLUSIVE')
        r = certify(x, w, [0,1], [0,1], [1,0], .1, radius=1)
        self.assertEqual(r['status'], 'NUMERICAL_INFEASIBILITY_WITNESS')
        self.assertAlmostEqual(r['witness']['raw_gap'], .1)
        replay = certify(x, w, [0,1], [0,1], [1,0], .1, radius=1,
                         witness=r['witness']['lambda'])
        self.assertEqual(replay, r)

    def test_budget_and_frozen_columns(self):
        x=np.array([[1.,0.]])
        w=np.zeros((2,3))
        r=certify(x,w,[0],[0],[1],1.,radius=.5,mutable_columns=[True,False,True])
        self.assertEqual(r['status'],'NUMERICAL_INFEASIBILITY_WITNESS')
        self.assertAlmostEqual(r['witness']['support_upper_bounds']['frobenius'],.5)
        r=certify(x,w,[0],[0],[1],1.,radius=2.,mutable_columns=[False,False,True])
        self.assertEqual(r['witness']['support_upper_bounds']['frobenius'],0.)

    def test_cap_and_protected_directions(self):
        x=np.array([[1.,0.]])
        w=np.zeros((2,2))
        r=certify(x,w,[0],[0],[1],.3,radius=5.,column_norm_cap=.1)
        self.assertEqual(r['witness']['active_bound'],'column_cap')
        self.assertAlmostEqual(r['witness']['raw_gap'],.1)
        r=certify(x,w,[0],[0],[1],.3,radius=5.,protected_basis=np.array([[1.],[0.]]),protected_radius=.1)
        self.assertEqual(r['witness']['active_bound'],'protected')
        self.assertAlmostEqual(r['witness']['raw_gap'],.3-.1*np.sqrt(2))
        self.assertEqual(certify(x,w,[0],[0],[1],.3,radius=5.,protected_basis=np.array([[0.],[1.]]),protected_radius=0)['status'],'INCONCLUSIVE')

    def test_grouped_support_matches_explicit_jacobian(self):
        rng=np.random.default_rng(42)
        d,v,m=7,13,23
        x=rng.normal(size=(m,d));w=rng.normal(size=(d,v))
        y=rng.integers(0,v,size=m);z=(y+rng.integers(1,v,size=m))%v
        mask=rng.random(v)>.25
        q=np.linalg.qr(rng.normal(size=(d,3)))[0]
        lam=rng.random(m);lam/=lam.sum()
        jac=np.zeros((m,d,v))
        for i in range(m):
            jac[i,:,y[i]]=x[i];jac[i,:,z[i]]=-x[i]
        g=np.einsum('i,ijk->jk',lam,jac);g[:,~mask]=0
        r=certify(x,w,np.arange(m),y,z,.2,radius=.8,mutable_columns=mask,
                  column_norm_cap=2.,protected_basis=q,protected_radius=.15,witness=lam)
        b=r['witness']['support_upper_bounds'];coeff=q.T@g
        self.assertAlmostEqual(b['frobenius'],.8*np.linalg.norm(g),places=12)
        self.assertAlmostEqual(b['column_cap'],2*np.linalg.norm(g,axis=0).sum()-(g*w).sum(),places=12)
        self.assertAlmostEqual(b['protected'],.8*np.linalg.norm(g-q@coeff)+.15*np.linalg.norm(coeff),places=12)

    def test_feasible_random_final_updates_never_certified(self):
        rng=np.random.default_rng(123)
        for _ in range(20):
            d,v,m=6,9,14
            x=rng.normal(size=(m,d));w=rng.normal(size=(d,v));delta=rng.normal(size=(d,v))*.1
            mutable=rng.random(v)>.3;delta[:,~mutable]=0
            q=np.linalg.qr(rng.normal(size=(d,2)))[0]
            y=rng.integers(v,size=m);z=(y+rng.integers(1,v,size=m))%v
            final=w+delta
            margins=np.einsum('ij,ij->i',x,final[:,y].T-final[:,z].T)
            before=(x.copy(),w.copy(),delta.copy())
            r=certify(x,w,np.arange(m),y,z,margins,radius=np.linalg.norm(delta)+1e-12,
                mutable_columns=mutable,column_norm_cap=np.linalg.norm(final,axis=0).max()+1e-12,
                protected_basis=q,protected_radius=np.linalg.norm(q.T@delta)+1e-12,iterations=16)
            self.assertEqual(r['status'],'INCONCLUSIVE')
            self.assertFalse(r['reachability_proven'])
            for old,new in zip(before,(x,w,delta)):
                np.testing.assert_array_equal(old,new)

    def test_nonuniform_joint_witness_search(self):
        # 2*x0 and -x0 can cancel only with an asymmetric mixture, and the
        # third independent constraint is individually feasible as well.
        x=np.array([[2.,0.],[1.,0.],[0.,1.]])
        r=certify(x,np.zeros((2,2)),[0,1,2],[0,1,0],[1,0,1],.1,radius=1.,iterations=128)
        self.assertEqual(r['status'],'NUMERICAL_INFEASIBILITY_WITNESS')
        self.assertGreater(r['witness']['raw_gap'],.05)

    def test_fail_closed_and_near_tie(self):
        x=np.array([[1.,0.]]);w=np.zeros((2,2))
        kw=dict(radius=1.)
        for invalid in ({'witness':[-1.]},{'protected_basis':[[2.],[0.]],'protected_radius':0.},
                        {'mutable_columns':[1,1]},{'radius':float('nan')},{'atol':0.}):
            with self.assertRaises(ValueError):
                certify(x,w,[0],[0],[1],.1,**(kw|invalid))
        with self.assertRaises(ValueError):certify(x,w,[0],[0],[0],.1,**kw)
        with self.assertRaises(ValueError):certify(x,w,[0.],[0],[1],.1,**kw)
        r=certify(x,w,[0],[0],[1],np.sqrt(2)+1e-10,**kw)
        self.assertEqual(r['status'],'INCONCLUSIVE')


if __name__=='__main__':
    unittest.main()
