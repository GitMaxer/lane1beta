import unittest
import numpy as np
from .source_geometry import learn_source,source_metrics
from .learned import apply

class SourceGeometryTests(unittest.TestCase):
 def test_exact_rank_and_repeat_source_guard(self):
  rng=np.random.default_rng(12001);groups=('a','a','b','b','c','c');x=rng.normal(size=(6,516));y=rng.normal(size=(6,516));ps=learn_source(x,y,groups);a=apply(x,ps,True);b=apply(y,ps,False);self.assertLess(float(np.max(abs(a@b.T))),1e-10);self.assertEqual(sum(round(np.trace(q))for q in ps),258);self.assertEqual(source_metrics(x,groups,ps)['total'],6)
  with self.assertRaises(ValueError):learn_source(x,y,('a','b','c','d','e','f'))

if __name__=='__main__':unittest.main()
