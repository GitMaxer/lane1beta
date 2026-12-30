import unittest
import numpy as np
from read_transport import Transport, AddressLedger

class TransportTest(unittest.TestCase):
    def setUp(self):
        self.q=np.eye(64,dtype=np.float32)[:2]
        self.new=np.zeros((2,516),dtype=np.float32)
        self.old=self.new.copy();self.old[:,0]=1
        self.m=Transport.fit(self.q,self.old,self.new,self.q,self.old,self.new)
        self.ledger=AddressLedger.capture('epoch',[1,2],self.q)
    def test_prior_only(self):
        o,a=self.ledger.apply(self.m,'epoch',[1,3],self.q,self.new,enabled=True)
        self.assertEqual(list(a),[True,False]);np.testing.assert_array_equal(o[0],self.old[0]);np.testing.assert_array_equal(o[1],self.new[1])
    def test_disabled_stale_or_rowless(self):
        for epoch,rows,on in [('epoch',[1,2],False),('other',[1,2],True),('epoch',[None,None],True)]:
            o,a=self.ledger.apply(self.m,epoch,rows,self.q,self.new,enabled=on)
            self.assertFalse(a.any());self.assertEqual(o.tobytes(),self.new.tobytes())
    def test_row_and_q_must_both_match(self):
        o,a=self.ledger.apply(self.m,'epoch',[2,1],self.q,self.new,enabled=True)
        self.assertFalse(a.any());self.assertEqual(o.tobytes(),self.new.tobytes())
    def test_strict_float32_q_and_epoch(self):
        with self.assertRaises(ValueError):AddressLedger.capture('epoch',[1,2],self.q.astype(np.float64))
        with self.assertRaises(ValueError):AddressLedger.capture('',[1,2],self.q)
    def test_calibration_refuses_opposite(self):
        m=Transport.fit(self.q,self.old,self.new,self.q,-self.old,self.new)
        self.assertEqual(m.alpha,0)
        o,a=self.ledger.apply(m,'epoch',[1,2],self.q,self.new,enabled=True)
        self.assertFalse(a.any());self.assertEqual(o.tobytes(),self.new.tobytes())
    def test_bound(self):
        p,a=self.m.propose(self.q,scoped=False)
        self.assertTrue(np.all(np.linalg.norm(p,axis=1)<=self.m.cap+1e-12))
    def test_input_validation(self):
        with self.assertRaises(ValueError):self.m.propose(np.zeros((1,64)))
        with self.assertRaises(ValueError):self.ledger.apply(self.m,'epoch',[1,2],self.q,np.full_like(self.new,np.nan),enabled=True)
    def test_nonfinite_norm_rejected(self):
        from read_transport import unit
        with self.assertRaises(ValueError):
            unit(np.array([[1e308,1e308]],dtype=np.float64))
if __name__=='__main__':unittest.main()
