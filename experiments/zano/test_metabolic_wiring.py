import unittest
from metabolic_wiring import step, redistribute

class Tests(unittest.TestCase):
    def test_bounds(self):
        x,e=[0.,0.],[1.,1.]
        for _ in range(1000):
            x,e=step(x,e,[[0,2],[2,0]],[1,0],1)
            self.assertTrue(all(0<=v<=1 for v in x+e))
    def test_energy_intervention(self):
        self.assertGreater(step([0],[1],[[0]],[1],20)[0][0],step([0],[0],[[0]],[1],20)[0][0])
    def test_recurrence_intervention(self):
        self.assertGreater(step([.5],[1],[[2]],[0],20)[0][0],step([.5],[1],[[0]],[0],20)[0][0])
    def test_recovery(self):
        self.assertGreater(step([0],[.1],[[0]],[0],100)[1][0],.1)
    def test_cost(self):
        self.assertLess(step([1],[1],[[0]],[0],100)[1][0],1)
    def test_budget(self):
        w=redistribute([1,1,0],[0,2,100],2,.5)
        self.assertAlmostEqual(sum(w),2); self.assertGreater(w[1],w[0]); self.assertEqual(w[2],0)
    def test_zero_time(self):
        self.assertEqual(step([.5],[.4],[[1]],[1],0),([.5],[.4]))
    def test_invalid(self):
        with self.assertRaises(ValueError): step([0],[1],[[0]],[1],-1)
        with self.assertRaises(ValueError): redistribute([0],[1],1,1)
if __name__=='__main__': unittest.main()
