import unittest,numpy as np
from allocation import candidate_margin,margins,choose
class Tests(unittest.TestCase):
 def test_exact_tiled(self):
  r=np.random.default_rng(42);B=r.normal(size=(11,33));y=r.integers(0,33,size=11);C=r.normal(size=(11,2));E=r.normal(size=(2,33));self.assertTrue(np.allclose(candidate_margin(B,y,C,E,tile=7),margins(B+C@E,y),atol=1e-12))
 def test_balanced_dose(self):
  r=np.random.default_rng(57);K=tuple(str(i)for i in range(36));ctx=np.repeat(range(4),9);B=r.normal(size=(36,10));y=r.integers(0,10,36);C=r.normal(size=(18,36,2))*.01;E=r.normal(size=(18,2,10))
  for mode in ("uniform","random","risk","benefit"):
   d=choose(B,y,K,K[18:],ctx,C,E,mode=mode);self.assertEqual(len(d["chosen"]),18);self.assertLessEqual(max(d["counts"].values()),2);self.assertEqual(sum(d["counts"][k]for k in K[18:27]),9);self.assertEqual(sum(d["counts"][k]for k in K[27:]),9)
 def test_invalid(self):
  with self.assertRaises((ValueError,TypeError)):choose(np.zeros((1,1)),[0],["a"],["a"],[0],np.zeros((1,1,2)),np.zeros((1,2,1)),mode="benefit")
if __name__=="__main__":unittest.main()
