import unittest
import numpy as np
from ziwago.scco.context_recovery import OriginTrace
from ziwago.scco.state_retention import RecencyBank

class ContextRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.x=np.zeros((48,3),np.uint8);self.x[24,1]=1;self.x[47,2]=1
        self.p=np.full(3,-1,np.int64);self.t=OriginTrace.seal(7,100,self.x,self.p,((0,12),(24,36)))
        self.q=np.zeros((12,3),np.uint8);self.q[3,0]=1
    def test_origin_not_recall(self):
        r=self.t.recover(7,0,148,self.q);self.assertEqual((r.origin_start,r.observed_start),(100,148));self.assertEqual(r.added_events,1);self.assertEqual(r.age[2,0],1);self.assertEqual(r.age[1,1],1);self.assertEqual(r.age[0,2],1)
    def test_no_mutation(self):
        a=self.t.original().copy();self.t.recover(7,0,148,self.q);np.testing.assert_array_equal(a,self.t.original());self.x[:]=1;np.testing.assert_array_equal(a,self.t.original());self.assertFalse(self.t.events().flags.writeable)
    def test_id_clock_length(self):
        for args in [(8,0,148,self.q),(7,0,147,self.q),(7,2,148,self.q),(7,0,148,self.q[:11]),(7,0,148,self.q+2)]:
            with self.assertRaises(ValueError):self.t.recover(*args)
    def test_noop_and_later_events(self):
        x=self.x.copy();x[46,0]=1;t=OriginTrace.seal(7,100,x,self.p,((0,12),(24,36)));r=t.recover(7,0,148,self.q);np.testing.assert_array_equal(r.age,t.original());np.testing.assert_array_equal(t.recover(7,1,148,x[24:36]).age,t.original())
    def test_independent_recency_oracle(self):
        rng=np.random.default_rng(31)
        for i in range(20):
            x=(rng.random((48,3))<.1).astype(np.uint8);q=(rng.random((12,3))<.2).astype(np.uint8);t=OriginTrace.seal(i,100,x,self.p,((0,12),(24,36)))
            for replace in (False,True):
                b=RecencyBank(3,start_tick=100,bands=(12,36,96));v=x.copy();v[:12]=q if replace else v[:12]|q
                for k,f in enumerate(v):a=b.step(100+k,f)
                np.testing.assert_array_equal(t.recover(i,0,148,q,replace=replace).age,a)
    def test_bounded_and_prior(self):
        p=np.array([90,-1,-1],np.int64);t=OriginTrace.seal(7,100,self.x,p,((0,12),));self.assertEqual(t.original()[2,0],1);self.assertEqual(t.payload_bytes,48*3+3*8)
        with self.assertRaises(ValueError):OriginTrace.seal(7,100,np.zeros((97,3)),p,((0,12),))
        with self.assertRaises(ValueError):OriginTrace.seal(7,100,self.x,p,((0,13),))
