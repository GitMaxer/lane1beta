import unittest,numpy as np
from lifecycle import *
class Tests(unittest.TestCase):
 def test_source_disjoint_and_identity(self):
  r=run(3481)
  self.assertTrue(all(v['identity_exact']for row in r['records']for v in row['models'].values()))
  self.assertTrue(all(v['coefficients']<=BUDGET for row in r['records']for k,v in row['models'].items()if k!='dense_full'))
 def test_hysteresis(self):
  b=Bank();e={k:(.0,1.)for k in EDGES};k=EDGES[0];e[k]=(.1,1.);self.assertEqual(b.step(e),());self.assertEqual(b.step(e),(k,))
  e[k]=(0.,1.);self.assertEqual(b.step(e),(k,));self.assertEqual(b.step(e),())
 def test_context_abstention(self):
  x,y,_=observed(3481,0,0,0,0,5);w=local_base(x,y);self.assertEqual(w.shape,(64,64));
  with self.assertRaises(RuntimeError):predict({},2,'adaptive',x)
 def test_random_world(self):
  r=run(3491,True);self.assertEqual(sum(len(x['models']['adaptive']['edges'])for x in r['records']),0)
if __name__=='__main__':unittest.main(verbosity=2)
