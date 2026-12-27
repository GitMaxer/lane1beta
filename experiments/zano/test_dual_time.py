import unittest
import numpy as np
from dual_time import Epoch,TraceSegment,validate_schedule,fixed_activity

class DualTimeTests(unittest.TestCase):
    def test_all_prefixes_real(self):
        for seed in range(50):
            r=np.random.default_rng(seed)
            x=r.uniform(0,8,(4,9))
            u=r.uniform(0,3,x.shape)
            s=TraceSegment(x,u,128)
            for k in range(129):
                np.testing.assert_allclose(s.at(k),x,atol=2e-13,rtol=0)
                x=np.clip(.85*x+u,0,8)

    def test_all_prefixes_fp32(self):
        for seed in range(50):
            r=np.random.default_rng(seed)
            x=r.uniform(0,8,(4,9)).astype(np.float32)
            u=r.uniform(0,2,x.shape).astype(np.float32)
            s=TraceSegment(x,u,128)
            for k in range(129):
                self.assertTrue(np.all(abs(s.at(k)-x)<=s.fp32_bound(k)))
                x=np.clip(x*np.float32(.85)+u,0,8)

    def test_decay_saturation(self):
        s=TraceSegment([8,0,8,2],[0,8,1.2,.3],64)
        self.assertAlmostEqual(s.at(64)[0],8*.85**64)
        self.assertEqual(s.at(1)[1],8)
        self.assertEqual(s.at(64)[1],8)
        self.assertAlmostEqual(s.at(64)[2],8)
        self.assertAlmostEqual(s.at(64)[3],2)

    def test_query_not_recursive(self):
        s=TraceSegment([1],[.7],50)
        v=s.at(40)
        s.at(2)
        np.testing.assert_array_equal(v,s.at(40))
        np.testing.assert_array_equal(s.at(0),[1])

    def test_snapshots_copied(self):
        x=np.array([1.]); u=np.array([.5])
        s=TraceSegment(x,u,3)
        x[:]=8; u[:]=8
        self.assertEqual(s.at(0)[0],1)
        self.assertAlmostEqual(s.at(1)[0],1.35)
        self.assertFalse(s.drive.flags.writeable)

    def test_invalid_queries(self):
        for x,u,h in [([-1],[0],1),([9],[1],1),([0],[np.nan],1),
                      ([0],[9],1),([1,2],[1],1),([1],[1],513),
                      ([1],[1],True)]:
            with self.assertRaises(ValueError): TraceSegment(x,u,h)
        s=TraceSegment([1],[1],3)
        for k in [-1,4,1.0,True]:
            with self.assertRaises(ValueError): s.at(k)

    def test_event_schedule(self):
        self.assertEqual(validate_schedule([Epoch(0,3),Epoch(3,5)],0)[-1].end,5)
        for e,t in [([],0),([Epoch(1,3)],0),([Epoch(0,3),Epoch(4,5)],0),
                    ([Epoch(0,3),Epoch(2,5)],0)]:
            with self.assertRaises(ValueError): validate_schedule(e,t)
        for a,b in [(0,0),(-1,0),(0,513),(False,2)]:
            with self.assertRaises(ValueError): Epoch(a,b)

    def test_near_fixed_not_fixed(self):
        a=np.array([1.,0.],dtype=np.float32)
        b=a.copy()
        self.assertTrue(fixed_activity(a,b))
        b[0]=np.nextafter(b[0],np.float32(2))
        self.assertFalse(fixed_activity(a,b))
        b=a.copy();b[1]=-0.
        self.assertFalse(fixed_activity(a,b))
        with self.assertRaises(ValueError):fixed_activity(a.astype(float),a)

if __name__=="__main__": unittest.main()
