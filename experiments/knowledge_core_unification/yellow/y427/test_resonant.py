import unittest
from types import SimpleNamespace
import numpy as np
if __package__:
    from .resonant import Packet, make_drive, pre_delta
else:
    from resonant import Packet, make_drive, pre_delta

class Test(unittest.TestCase):
    def packet(self):return Packet.from_field(SimpleNamespace(rows=((0,11,(.1,.2,.7)),(45,42,(.8,.1,.1)))), 'a'*64)
    def test_invariance(self):
        p=self.packet();b=p.payload;h=p.h_sha
        a=make_drive(p,[1,1],1);c=make_drive(p,[.2,1],1)
        self.assertNotEqual(a.tolist(),c.tolist()); self.assertEqual(p.payload,b);self.assertEqual(p.h_sha,h)
        self.assertAlmostEqual(a.sum(),1);self.assertAlmostEqual(c.sum(),1)
        self.assertFalse(p.h().flags.writeable)
    def test_sham_and_budget(self):
        p=self.packet();a=make_drive(p,[1,1],.6);b=make_drive(p,[1,1],.6,sham=True)
        np.testing.assert_array_equal(np.sort(a,axis=1),np.sort(b,axis=1))
        self.assertAlmostEqual(abs(pre_delta(a)).sum(),.6)
        self.assertFalse(np.array_equal(a,b))
    def test_refusal(self):
        p=self.packet()
        for g in ([0,0],[1,2],[-1,1],[np.nan,1],[1]):
            with self.assertRaises(ValueError): make_drive(p,g,1)
        with self.assertRaises(ValueError):Packet(p.payload[:-1],p.source_pin,p.h_sha).h()
        with self.assertRaises(ValueError):Packet.from_field(SimpleNamespace(rows=((0,2,(1.,1.,0.)),)), 'a'*64)
if __name__=='__main__':unittest.main()
