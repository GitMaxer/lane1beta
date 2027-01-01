"""Structural and synthetic-event contracts; no native outcome claims."""
from dataclasses import replace
import unittest

import numpy as np

from .conductance import AGDConductance,ChemistrySample


def mask(seed=1, paired=False):
    rng=np.random.default_rng(seed)
    n=32 if paired else 64
    parts=np.tile(np.arange(7),int(np.ceil(n/7)))[:n]
    parts=rng.permutation(parts)
    if paired:
        parts=np.repeat(parts,2)
    return np.arange(7)[:,None]==parts[None,:]


def feedback(c,tick,*,seed=2,chem=None,only_branch=None,sign=1,remember=True):
    rng=np.random.default_rng(seed)
    m=np.asarray(c.branch_mask)
    x=rng.uniform(.25,1.0,(7,64)).astype(np.float32)*m
    w=rng.uniform(.5,1.0,(7,64)).astype(np.float32)*m
    act=np.ones((1,6,7),dtype=np.float32)
    on=np.ones_like(act,dtype=bool)
    if only_branch is not None:
        x[np.arange(7)!=only_branch]=0
        act[:,:,np.arange(7)!=only_branch]=0
        on[:,:,np.arange(7)!=only_branch]=False
    s=np.full((1,6),int(sign>0),dtype=np.float32)
    pred=np.full((1,6),.2 if sign>0 else .8,dtype=np.float32)
    x=c.modulate(x)   # exact delivered correction for this synthetic event
    return c.observe(tick,x,w,act,on,s,pred,
                     chem or ChemistrySample(.9,.1,.8,.7,1.),remember=remember)


class ContactContracts(unittest.TestCase):
    def test_native_mask_and_no_dense_connectivity(self):
        m=mask()
        x=np.ones((7,64),np.float32)
        w=np.arange(448,dtype=np.float32).reshape(7,64)/448
        w_before=w.copy();x_before=x.copy()
        p=AGDConductance(m)
        self.assertEqual(p.parameter_bytes,64*4)
        self.assertEqual(p.contact_count,64)
        self.assertEqual(p.group_count,64)
        self.assertTrue(np.all(p.multipliers[~m]==0))
        self.assertTrue(np.all(p.multipliers[m]==1))
        projected=p.modulate(x)
        np.testing.assert_array_equal(projected,m)
        np.testing.assert_array_equal(p.scatter(x),np.ones(64,np.float32))
        np.testing.assert_allclose(p.drive(x,w),(w*m).sum(-1),atol=1e-6)
        np.testing.assert_array_equal(w,w_before)
        np.testing.assert_array_equal(x,x_before)
        for obj in (p.parameters,p.multipliers,projected,p.branch_mask):
            with self.assertRaises(ValueError):
                obj.setflags(write=True)
        with self.assertRaises(ValueError):
            AGDConductance(np.ones((7,64)))

    def test_sparse_local_protection_and_bounded_trust(self):
        m=mask()
        protect=m.copy()
        protect[2]=False
        # Freeze every branch except the one with observed local event.
        p=AGDConductance(m,protected=protect,max_contacts=3,max_step=.025,trust_radius=.035)
        before=p.multipliers.copy(); old=p.digest
        receipt=feedback(p,10,only_branch=2)
        self.assertEqual(p.digest,old)
        self.assertGreater(p.receipt_bytes,0)
        self.assertEqual(receipt.branch_participation.tolist(),[False,False,True,False,False,False,False])
        update=p.settle(receipt,current_tick=10)
        self.assertTrue(update.accepted,update.status)
        self.assertEqual(update.changed_branches,(2,))
        self.assertLessEqual(update.changed_contacts,3)
        self.assertLessEqual(update.update_norm,.035001)
        delta=p.multipliers-before
        self.assertLessEqual(np.max(np.abs(delta)),.025001)
        np.testing.assert_array_equal(delta[protect],0.)
        self.assertEqual(p.receipt_bytes,0)
        self.assertNotEqual(p.digest,old)
        self.assertFalse(p.settle(receipt,current_tick=10))
        self.assertEqual(np.count_nonzero(delta),update.changed_contacts)

    def test_chemistry_intervention_at_equal_evidence(self):
        m=mask()
        samples=[ChemistrySample(.9,.1,.8,.7,1.),
                 ChemistrySample(.9,.1,.2,.7,1.),
                 ChemistrySample(.9,.1,.8,.2,1.),
                 ChemistrySample(.6,.5,.8,.7,1.),
                 ChemistrySample(.1,.1,.8,.7,1.),
                 ChemistrySample(.9,.1,.8,.7,0.),
                 ChemistrySample(.9,.1,.8,.7,1.,awake=False)]
        updates=[]
        for chem in samples:
            p=AGDConductance(m,max_step=.1,trust_radius=.2,learning_rate=.15)
            receipt=feedback(p,3,chem=chem)
            updates.append(p.settle(receipt,current_tick=3))
        self.assertTrue(updates[0].accepted)
        for u in updates[1:4]:
            self.assertTrue(u.accepted)
            self.assertLess(u.gate,updates[0].gate)
            self.assertLess(u.update_norm,updates[0].update_norm)
        for u in updates[4:]:
            self.assertFalse(u)
            self.assertEqual(u.status,"chemistry_closed")
            self.assertEqual(u.before_digest,u.after_digest)

    def test_no_future_clone_foreign_replay_or_expiry(self):
        m=mask()
        p=AGDConductance(m,max_delay=3)
        q=AGDConductance(m,max_delay=3)
        a=feedback(p,5);b=feedback(q,5)
        before=p.digest
        self.assertFalse(p.settle(replace(a),current_tick=5))
        self.assertFalse(p.settle(b,current_tick=5))
        with self.assertRaises(ValueError):
            p.settle(a,current_tick=4)
        self.assertEqual(p.digest,before)
        self.assertEqual(p.settle(a,current_tick=9).status,"expired")
        self.assertEqual(p.digest,before)
        c=feedback(p,10)
        d=feedback(p,12)
        self.assertTrue(p.settle(c,current_tick=12))
        self.assertFalse(p.settle(c,current_tick=12))
        self.assertTrue(p.settle(d,current_tick=12))
        e=feedback(p,13,remember=False)
        self.assertFalse(p.settle(e,current_tick=13))
        self.assertEqual(p.receipt_bytes,0)

    def test_delayed_stale_parameters_and_rollback(self):
        p=AGDConductance(mask(),max_version_lag=0)
        before=p.snapshot()
        a=feedback(p,1);b=feedback(p,2)
        self.assertTrue(p.settle(a,current_tick=2))
        self.assertEqual(p.settle(b,current_tick=2).status,"stale_parameter_version")
        c=feedback(p,3)
        self.assertEqual(p.restore(before),before.digest)
        self.assertFalse(p.settle(c,current_tick=3))
        with self.assertRaises(ValueError):
            p.restore(replace(before))
        with self.assertRaises(ValueError):
            feedback(p,3)
        self.assertTrue(p.settle(feedback(p,4),current_tick=4))

    def test_paired_event_not_average_cross_example(self):
        m=mask();p=AGDConductance(m,max_contacts=1)
        x=np.zeros((2,7,64),np.float32)
        b,d=np.argwhere(m)[0]
        x[0,b,d]=1.;x[1,b,d]=-1.
        w=np.ones((7,64),np.float32)*m
        act=np.zeros((2,1,7),np.float32);act[:,:,b]=1.
        on=np.zeros_like(act,dtype=bool);on[:,:,b]=True
        # Pre and residual averages are separately zero, but paired event
        # correlations are positive. Cross-example average product is wrong.
        r=p.observe(1,x,w,act,on,np.array([[1],[0]]),np.array([[.25],[.75]]),
                    ChemistrySample(1.,0.))
        self.assertGreater(np.max(r.contact_eligibility),.01)
        u=p.settle(r,current_tick=1)
        self.assertTrue(u)
        self.assertGreater(p.multipliers[b,d],1.)

    def test_complete_plane_joint_rotation_covariance(self):
        m=mask(paired=True)
        p=AGDConductance(m,tie_planes=True,max_contacts=64)
        q=AGDConductance(m,tie_planes=True,max_contacts=64)
        self.assertEqual(p.group_count,32)
        rng=np.random.default_rng(42)
        x=rng.normal(size=(7,64)).astype(np.float32)*m
        w=rng.normal(size=(7,64)).astype(np.float32)*m
        theta=rng.uniform(-np.pi,np.pi,size=(7,32))
        def rotate(x):
            z=x[:,::2]+1j*x[:,1::2]
            z*=np.exp(1j*theta)
            y=np.empty_like(x);y[:,::2]=z.real;y[:,1::2]=z.imag
            return y
        y,v=rotate(x),rotate(w)
        act=np.ones((1,2,7),np.float32)
        on=np.ones_like(act,dtype=bool)
        actual=np.ones((1,2),np.float32);pred=np.full_like(actual,.1)
        for tick in range(1,6):
            np.testing.assert_allclose(p.drive(x,w),q.drive(y,v),atol=2e-6,rtol=2e-6)
            a=p.observe(tick,p.modulate(x),w,act,on,actual,pred,ChemistrySample(1.,0.))
            b=q.observe(tick,q.modulate(y),v,act,on,actual,pred,ChemistrySample(1.,0.))
            self.assertTrue(p.settle(a,current_tick=tick))
            self.assertTrue(q.settle(b,current_tick=tick))
            np.testing.assert_allclose(p.parameters,q.parameters,atol=3e-7,rtol=3e-7)
        np.testing.assert_allclose(p.multipliers[:,::2],p.multipliers[:,1::2],atol=0.)
        # This is gauge covariance only for complete same-branch native planes.
        # It is deliberately *not* asserted for the stock random split mask.

    def test_reject_nonfinite_and_noncontact_before_clock_mutation(self):
        p=AGDConductance(mask())
        before=p.digest
        bad=np.ones((7,64),np.float32)
        act=np.ones((1,1,7),np.float32)
        on=np.ones_like(act,dtype=bool)
        with self.assertRaises(ValueError):
            p.observe(1,bad,p.multipliers,act,on,[[1]],[[.5]],ChemistrySample(1,0))
        valid=p.modulate(np.ones_like(bad))
        with self.assertRaises(ValueError):
            p.observe(1,valid,p.multipliers,act,on,[[1]],[[np.nan]],ChemistrySample(1,0))
        self.assertEqual(p.digest,before)
        self.assertEqual(p.receipt_bytes,0)
        self.assertTrue(p.settle(feedback(p,1),current_tick=1))

    def test_zero_delivery_or_branch_activity_no_learning(self):
        p=AGDConductance(mask())
        z=np.zeros((7,64),np.float32)
        x=p.modulate(np.ones_like(z))
        on=np.zeros((1,2,7),dtype=bool)
        act=np.zeros_like(on,dtype=np.float32)
        for i,(current,a) in enumerate(((z,np.ones_like(act)),(x,act))):
            r=p.observe(i+1,current,p.multipliers,a,on,[[1,1]],[[0.,0.]],ChemistrySample(1,0))
            u=p.settle(r,current_tick=i+1)
            self.assertFalse(u)
            self.assertEqual(u.before_digest,u.after_digest)
        self.assertEqual(p.parameter_version,0)

if __name__=="__main__":
    unittest.main()
