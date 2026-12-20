import unittest
import numpy as np
from ziwago.scco.state_retention import RecencyBank

class StateRetentionTests(unittest.TestCase):
    def test_age_boundaries_expiry(self):
        b=RecencyBank(2,bands=(2,4,6),start_tick=9)
        for t in range(9,16):
            x=b.step(t,[t==9,t==11]); self.assertEqual(int(x[:,0].sum()),int(t<15))
            if t<15:self.assertEqual(int(np.argmax(x[:,0])),(t-9)//2)
        self.assertEqual(b.last[0],-1)
    def test_overwrite_and_no_future(self):
        b=RecencyBank(1,bands=(1,3));b.step(0,[1]);self.assertEqual(b.step(1,[0]).tolist(),[[0],[1]])
        self.assertEqual(b.step(2,[1]).tolist(),[[1],[0]])
    def test_snapshot_and_invalid_atomic(self):
        b=RecencyBank(2);b.step(0,[0,1]);s=b.snapshot()
        for t,x in [(2,[0,1]),(1,[0,2]),(1,[1])]:
            with self.assertRaises(ValueError):b.step(t,x)
        self.assertEqual(b.next_tick,1);self.assertTrue(np.array_equal(b.last,s['last']))
        x=b.step(1,[1,0]);b.restore(s);self.assertTrue(np.array_equal(x,b.step(1,[1,0])))
        s['last'][0]=100
        with self.assertRaises(ValueError):b.restore(s)
    def test_stream_isolation(self):
        a=RecencyBank(1);b=RecencyBank(1);a.step(0,[1]);self.assertEqual(b.step(0,[0]).sum(),0)
        with self.assertRaises(ValueError):RecencyBank(2,bands=(3,2))
