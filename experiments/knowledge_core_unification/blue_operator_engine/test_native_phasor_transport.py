import unittest
import numpy as np
from .native_phasor_transport import balanced_bins,operators,construct,labels_from_bins,score,fit_ridge,predict,pack,unpack,DIMS,ARMS,ANGLE
from .phasors import SpikeEvents

class TestNativePhasorTransport(unittest.TestCase):
    def test_balanced_rank_phase_and_immutable_h(self):
        rng=np.random.default_rng(42);h=rng.normal(size=64);pin=h.tobytes()
        b=balanced_bins(h);y=labels_from_bins(b)
        self.assertEqual(y.shape,(4,32))
        self.assertTrue(np.all(y.sum(0)==1));self.assertTrue(np.all(y.sum(1)==8))
        self.assertEqual(h.tobytes(),pin)

    def test_noncommuting_grid_operators_inverse(self):
        A,B=operators();b=balanced_bins(np.arange(64,dtype=float))
        ev=SpikeEvents((32,),4,np.arange(32),b)
        x=A.then(B).apply_events(ev);z=B.then(A).apply_events(ev)
        self.assertFalse(np.array_equal(A.then(B).permutation,B.then(A).permutation))
        np.testing.assert_array_equal(x.time_bins,B.apply_events(A.apply_events(ev)).time_bins)
        np.testing.assert_array_equal(z.time_bins,A.apply_events(B.apply_events(ev)).time_bins)
        np.testing.assert_array_equal(A.then(B).inverse().apply_events(x).time_bins,b)

    def test_physical_contract(self):
        rng=np.random.default_rng(34);h=rng.normal(size=64);raw=rng.normal(size=64)
        sched,stim,anchor,_=construct(h,raw,123)
        for arm in ARMS:
            np.testing.assert_allclose(np.linalg.norm(stim[arm],axis=1),1.,atol=1e-7)
            np.testing.assert_allclose(stim[arm]@anchor,np.cos(ANGLE),atol=1e-7)
        np.testing.assert_array_equal(sched["AB"].sum(0),sched["BA"].sum(0))
        np.testing.assert_allclose(stim["AB"].sum(0),stim["BA"].sum(0),atol=1e-7)
        np.testing.assert_array_equal(sched["sham_AB"].sum(1),sched["AB"].sum(1))
        self.assertTrue(np.all(anchor[::2]==0))
        self.assertTrue(np.all(np.count_nonzero(stim["AB"][:,::2],axis=1)==8))
        self.assertTrue(np.all(np.count_nonzero(stim["static"][:,::2],axis=1)==32))

    def test_readout_metrics(self):
        rng=np.random.default_rng(1)
        y=labels_from_bins(balanced_bins(rng.normal(size=64)))
        a=score(y,y);self.assertEqual(a["correct_events"],32);self.assertEqual(a["exact_ticks"],4);self.assertEqual(a["exact_cycles"],1)
        x=np.tile(y,(8,1));m=fit_ridge(x,x,.001);z=predict(m,x)
        self.assertEqual(score(x,z)["correct_events"],x.sum())

    def test_receipt_roundtrip(self):
        x=np.random.default_rng(8).normal(size=(2,3)).astype(np.float32)
        np.testing.assert_array_equal(unpack(pack(x)),x)

if __name__=="__main__":unittest.main()
