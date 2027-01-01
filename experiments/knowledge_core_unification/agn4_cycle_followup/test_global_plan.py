import unittest,itertools,numpy as np
from global_count_plan import choose_joint
class PlanTests(unittest.TestCase):
 def test_redistribution_between_zones(self):
    opts=[[(0,0,0,0),(.6,1,-1,1)],[(0,0,0,0),(.6,-1,1,1)]];p,v,_=choose_joint(opts);self.assertEqual(p,(1,1));self.assertAlmostEqual(v,1.2)
 def test_exact_vs_exhaustive(self):
    for seed in range(64):
      r=np.random.default_rng(seed);opts=[]
      for _ in range(3):opts.append([(0,0,0,0)]+[(a,int(r.integers(-2,3)),int(r.integers(-2,3)),i+1) for i,a in enumerate((.1,.2,.35,.45,.6))])
      p,v,_=choose_joint(opts);valid=[(sum(x[0] for x in z),tuple(x[3] for x in z)) for z in itertools.product(*opts) if sum(x[1] for x in z)==sum(x[2] for x in z)==0]
      best=max(x[0] for x in valid);self.assertAlmostEqual(v,best);self.assertTrue(any(path==p and abs(score-v)<1e-12 for score,path in valid))
if __name__=='__main__':unittest.main()
