import unittest
from adaptive_dynamics import relax, receptor_availability as avail, memory_step

class DynamicsTests(unittest.TestCase):
    def test_semigroup(self):
        self.assertAlmostEqual(relax(relax(.2,1,20,7),1,20,13),relax(.2,1,20,20))
    def test_desensitization(self):
        self.assertLess(avail(1,1,.1,.01,100),.1)
    def test_recovery(self):
        self.assertGreater(avail(.1,0,.1,.01,500),.99)
    def test_availability_semigroup(self):
        self.assertAlmostEqual(avail(avail(.5,.8,.1,.02,10),.8,.1,.02,20),avail(.5,.8,.1,.02,30))
    def test_timescale_separation(self):
        x=memory_step((0,0,0),1,(5,50,500),100)
        self.assertGreater(x[0],x[1]); self.assertGreater(x[1],x[2])
        y=memory_step(x,0,(5,50,500),100)
        self.assertGreater(y[2],y[0])
    def test_invalid(self):
        with self.assertRaises(ValueError): relax(0,1,0,1)
        with self.assertRaises(ValueError): avail(1,2,.1,.1,1)
    def test_zero_time(self):
        self.assertEqual(memory_step((.2,.3),1,(5,50),0),(.2,.3))

if __name__ == '__main__': unittest.main()
