"""Deterministic cross-backend regression, independent of BLAS rounding."""
import unittest
import numpy as np
from experiments.knowledge_core_unification.hmce.source_typed_perception import _ConflictIndex,_CONFLICT_ULP_BOUND
from experiments.knowledge_core_unification.hmce import Profile
class Tests(unittest.TestCase):
 def test_roundoff_conflict_masks_only_same_axis(self):
  x=np.eye(64)[0];y=x.copy();y[1]=np.finfo(np.float64).eps*4
  self.assertNotEqual(x.tobytes(),y.tobytes());self.assertLess(np.max(np.abs(x-y)),_CONFLICT_ULP_BOUND)
  index=_ConflictIndex([(x,Profile({'hub':0.,'literal':1.})),(y,Profile({'hub':1.,'literal':1.}))]);self.assertEqual(index.categories(x),frozenset({'hub'}));self.assertEqual(index.categories(y),frozenset({'hub'}))
  z=x.copy();z[1]=-np.finfo(np.float64).eps*2;self.assertEqual(index.categories(z),frozenset({'hub'}))
 def test_real_distinct_geometry_does_not_group(self):
  x=np.eye(64)[0];y=x.copy();y[1]=1e-10;index=_ConflictIndex([(x,Profile({'hub':0.})),(y,Profile({'hub':1.}))]);self.assertFalse(index.categories(x));self.assertFalse(index.categories(y))
 def test_exact_neutral_and_other_category_unchanged(self):
  x=np.eye(64)[0];index=_ConflictIndex([(x,Profile({'hub':0.,'literal':.5})),(x,Profile({'hub':1.,'literal':1.}))]);self.assertEqual(index.categories(x),frozenset({'hub'}));self.assertEqual(len(index.x),1)
 def test_no_transitive_chain_labels(self):
  e=_CONFLICT_ULP_BOUND;x=np.eye(64)[0];y=x.copy();z=x.copy();y[1]=e*.75;z[1]=e*1.5
  index=_ConflictIndex([(x,Profile({'hub':0.})),(y,Profile({'literal':1.})),(z,Profile({'hub':1.}))]);self.assertFalse(index.bad[0]);self.assertFalse(index.bad[2]);self.assertEqual(index.bad[1],frozenset({'hub'}));self.assertEqual(index.categories(x),frozenset({'hub'})) # conservative refusal near witnessed conflict, not a positive merge
 def test_order_invariant_sorted_search_and_exact_bound(self):
  rng=np.random.default_rng(9981);rows=[]
  for i in range(60):
   v=rng.normal(size=64);v/=np.linalg.norm(v);rows.append((v,Profile({'hub':float(i%2)})))
  base=rows[3][0];z=base.copy();z[0]=np.nextafter(z[0],np.inf);rows.append((z,Profile({'hub':0.})));a=_ConflictIndex(rows);b=_ConflictIndex(list(reversed(rows)))
  for x,_ in rows:self.assertEqual(a.categories(x),b.categories(x))
  self.assertEqual(a.categories(base),frozenset({'hub'}))
