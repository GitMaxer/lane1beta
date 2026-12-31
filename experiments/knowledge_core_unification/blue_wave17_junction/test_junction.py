import unittest,itertools
from dataclasses import replace
import numpy as np
from .benchmark import fixture,FACETS
from .junction import fit,infer,_validate,exact_structure,structure
from ..blue_wave17_hypergraph.hypergraph import _ll,_counts
import math
from ..blue_wave17_hypergraph.hypergraph import observations

class JunctionTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.owner,cls.fq,cls.cq,cls.held,cls.hq,cls.dims=fixture(11311,'overlap-noisy',144,72,48)
  cls.model,cls.models,cls.cal=fit(cls.owner,cls.fq,cls.cq,FACETS)
  cls.r=observations(cls.held,cls.hq,FACETS,'validate')[0];cls.loc=cls.r.location
 def test_normalization_and_running_intersection(self):
  model=self.models['junction'];self.assertLess(model.parameters,self.models['dense'].parameters);self.assertTrue(any(f.separator for f in model.factors));_validate(tuple((f.axes,f.separator)for f in model.factors),len(FACETS))
  s,x,r=infer(self.owner,model,{},FACETS,location=self.loc);self.assertEqual(s,'inferred_candidate_only');self.assertAlmostEqual(x.sum(),1.)
  expected=np.ones((3,)*len(FACETS))
  for f in model.factors:expected*=f.conditional(model.alpha).reshape(tuple(3 if i in f.axes else 1 for i in range(len(FACETS))))
  np.testing.assert_allclose(x,expected,rtol=0,atol=1e-14);self.assertAlmostEqual(expected.sum(),1.)
 def test_partial_exact_elimination_and_order(self):
  model=self.models['junction'];_,full,_=infer(self.owner,model,{},FACETS,location=self.loc)
  for n in range(1,5):
   for known in itertools.combinations(FACETS,n):
    cue={i:self.r.labels[FACETS.index(i)] for i in known};unknown=tuple(i for i in FACETS if i not in cue);targets=unknown[::-2]
    status,p,receipt=infer(self.owner,model,cue,targets,location=self.loc)
    if p is None:continue
    q=full[tuple(cue.get(i,slice(None)) for i in FACETS)];q=q/q.sum();q=q.sum(axis=tuple(j for j,i in enumerate(unknown) if i not in targets));ordered=tuple(i for i in unknown if i in targets);q=q.transpose(tuple(ordered.index(i) for i in targets))
    np.testing.assert_allclose(p,q,rtol=0,atol=2e-14);self.assertLessEqual(receipt['peak_tensor_cells'],729)
 def test_invalid_forgery_and_source_separation(self):
  m=self.models['junction'];forged=replace(m,factors=m.factors[::-1]);self.assertEqual(infer(self.owner,forged,{},FACETS,location=self.loc)[0],'stale')
  self.assertEqual(infer(self.owner,m,{},FACETS,location=('other',*self.loc[1:]))[0],'wrong_scope')
  with self.assertRaises(ValueError):fit(self.owner,self.fq,self.fq,FACETS)
  with self.assertRaises(ValueError):_validate((((0,1),()),((1,2),()),((3,4,5),())),6)
 def test_exact_search_vs_greedy_and_cap(self):
  rows=observations(self.owner,self.fq,FACETS,'fit');x=np.array([r.labels for r in rows]);st,receipt=exact_structure(x,3)
  def sc(a):return _ll(_counts(x,a))-.5*(3**len(a)-1)*math.log(len(x)) if a else 0.
  v=lambda q:sum(sc(a)-sc(s) for a,s in q)
  self.assertGreaterEqual(v(st)+1e-8,v(structure(x,3)));self.assertAlmostEqual(v(st),receipt['objective'],places=9);self.assertLess(receipt['states'],200000)
  with self.assertRaisesRegex(ValueError,'state cap'):exact_structure(x,3,max_states=2)
 def test_cal_selects_overlap_under_noise(self):
  self.assertEqual(self.model.method,'junction');self.assertGreater(self.cal['junction']['lower'],0)

if __name__=='__main__':unittest.main()
