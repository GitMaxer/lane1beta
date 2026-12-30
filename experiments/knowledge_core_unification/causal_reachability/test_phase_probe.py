"""Independent mechanical tests for causal pre-tick readiness rule."""
import unittest
import numpy as np
from reachability import DIRECTIONS
from phase_probe import should_fire,static,case_keys


class Tests(unittest.TestCase):
    def test_not_refractory(self):
        self.assertTrue(should_fire(np.zeros(64),1,False))
        self.assertFalse(should_fire(np.ones(64),1,False))

    def test_fraction_cutoff(self):
        x=np.zeros(64);x[:3]=1
        self.assertTrue(should_fire(x,0,False))
        x[3]=1;self.assertFalse(should_fire(x,0,False))

    def test_time_and_single_fire(self):
        self.assertFalse(should_fire(np.zeros(64),3,False))
        self.assertFalse(should_fire(np.zeros(64),1,True))

    def test_cost_and_protection(self):
        for i,s,a in case_keys():
            d=[static(s*DIRECTIONS[i],a,m) for m in ("t1","t2","t3","long")]
            for m in d[:3]:self.assertAlmostEqual(np.sum(m*m),a*a)
            self.assertAlmostEqual(np.sum(d[-1]*d[-1]),3*a*a)
            self.assertTrue(all(np.all(m[-1]==0) for m in d))


if __name__=="__main__":unittest.main()
