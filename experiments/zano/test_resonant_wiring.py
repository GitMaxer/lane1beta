import unittest
import numpy as np
from resonant_wiring import estimate_lag,propose_delay,resonant_gain

DS=tuple(range(3,25))

def shifted(x,d):
    return np.r_[np.zeros(d),x[:-d]]

def planted(seed=32,d=13,n=1200):
    rng=np.random.default_rng(seed)
    c=rng.normal(size=n)
    s=rng.normal(size=n)
    t=.8*shifted(s,d)+.25*rng.normal(size=n)
    return s+.7*c,t+.5*c,c

class ResonantTests(unittest.TestCase):
    def test_planted_delay(self):
        for seed in range(10):
            x,y,c=planted(seed)
            r=estimate_lag(x,y,nuisance=c,delays=DS)
            self.assertTrue(r.accepted,r)
            self.assertEqual(r.proposed_delay,13)
            self.assertGreater(r.validation_gain,.7)
    def test_observed_shared_driver(self):
        for seed in range(10):
            rng=np.random.default_rng(seed); c=rng.normal(size=1200)
            x=c+.25*rng.normal(size=len(c))
            y=shifted(c,13)+.25*rng.normal(size=len(c))
            conf=np.column_stack((c,shifted(c,13)))
            r=estimate_lag(x,y,nuisance=conf,delays=DS)
            self.assertFalse(r.accepted,r)
    def test_period_alias(self):
        t=np.arange(1600); x=np.sin(2*np.pi*t/8.); y=np.sin(2*np.pi*(t-5)/8.)
        r=estimate_lag(x,y,delays=DS,source_phase=t*.2,target_phase=t*.2)
        self.assertFalse(r.accepted)
        self.assertEqual(r.reason,"ambiguous_train_delay")
        self.assertEqual(resonant_gain(r,enabled=True),1.)
    def test_independent_null(self):
        for seed in range(10):
            rng=np.random.default_rng(seed)
            r=estimate_lag(rng.normal(size=1200),rng.normal(size=1200),delays=DS)
            self.assertFalse(r.accepted)
    def test_change_after_train(self):
        rng=np.random.default_rng(42); n=1600
        x=rng.normal(size=n); y=shifted(x,13)
        y[960:]=shifted(x,19)[960:]
        r=estimate_lag(x,y,delays=DS)
        self.assertEqual(r.proposed_delay,13)
        self.assertFalse(r.accepted)
        self.assertEqual(propose_delay(8,r,enabled=True),8)
    def test_phase_paired_and_sham(self):
        x,y,c=planted(); rng=np.random.default_rng(1)
        p=rng.uniform(-np.pi,np.pi,len(x)); q=shifted(p,13)+.4
        r=estimate_lag(x,y,nuisance=c,delays=DS,source_phase=p,target_phase=q)
        self.assertGreater(resonant_gain(r,enabled=True),1.19)
        self.assertEqual(resonant_gain(r),1.)
        self.assertEqual(propose_delay(8,r),8)
        self.assertEqual(propose_delay(8,r,enabled=True),9)
        self.assertEqual(propose_delay(20,r,enabled=True),19)
        r2=estimate_lag(x,y,nuisance=c,delays=DS,source_phase=p+3.1,target_phase=q+3.1)
        self.assertAlmostEqual(r.phase_validation_alignment,r2.phase_validation_alignment)
        q[720:]+=np.pi
        r3=estimate_lag(x,y,nuisance=c,delays=DS,source_phase=p,target_phase=q)
        self.assertTrue(r3.accepted)
        self.assertEqual(resonant_gain(r3,enabled=True),1.)
    def test_reverse_direction(self):
        x,y,c=planted()
        self.assertFalse(estimate_lag(y,x,nuisance=c,delays=DS).accepted)
    def test_small_and_constant(self):
        r=estimate_lag(np.ones(100),np.ones(100),delays=DS)
        self.assertEqual(r.reason,"insufficient_history")
        r=estimate_lag(np.ones(1200),np.ones(1200),delays=DS)
        self.assertEqual(r.reason,"insufficient_innovation")
    def test_input_readonly_admission(self):
        x,y,c=planted(); before=x.copy()
        estimate_lag(x,y,nuisance=c,delays=DS)
        np.testing.assert_array_equal(x,before)
        with self.assertRaises(ValueError): estimate_lag(x+1j,y,delays=DS)
        with self.assertRaises(ValueError): estimate_lag(x,y[:-1],delays=DS)
        with self.assertRaises(ValueError): estimate_lag(x,y,delays=(0,5))
        with self.assertRaises(ValueError): estimate_lag(x,y,source_phase=x,delays=DS)
        with self.assertRaises(ValueError): estimate_lag(x,y,nuisance=np.full(len(x),np.nan),delays=DS)
    def test_inflight_event_remains_at_emission_delay(self):
        from temporal_connectome import Link,Transport
        x,y,c=planted(); r=estimate_lag(x,y,nuisance=c,delays=DS)
        transport=Transport()
        transport.emit(Link(0,12,1.),1.)
        transport.advance(1)
        new_delay=propose_delay(12,r,enabled=True)
        self.assertEqual(new_delay,13)
        transport.emit(Link(0,new_delay,1.),2.)
        self.assertEqual(transport.advance(30),[(12,0,1.),(14,0,2.)])

    def test_hidden_common_cause_counterexample(self):
        rng=np.random.default_rng(7); c=rng.normal(size=1200)
        x=c+.1*rng.normal(size=len(c)); y=shifted(c,13)+.1*rng.normal(size=len(c))
        r=estimate_lag(x,y,delays=DS)
        # Observationally indistinguishable from a directed path: document,
        # don't pretend the predictive gate proves biological causation.
        self.assertTrue(r.accepted)
        self.assertEqual(r.proposed_delay,13)
if __name__=="__main__": unittest.main()
