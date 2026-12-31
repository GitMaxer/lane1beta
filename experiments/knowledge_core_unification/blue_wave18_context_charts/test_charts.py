import unittest,dataclasses
import numpy as np
from .benchmark import fixture
from .charts import fit,infer,choose_topology,_adaptive,Factor
from ..blue_wave17_hypergraph.benchmark import FACETS
from ..blue_wave17_hypergraph.hypergraph import observations
class TestCharts(unittest.TestCase):
 def test_source_controls_and_unknown(self):
  owner,C,H,Q,_=fixture(15299,'shift',n=48,t=24,g=24,h=9);models,_=fit(owner,C,FACETS);a=models['adaptive'];s=models['context_sham']
  self.assertFalse(a.execution_permitted);self.assertEqual(infer(owner,a,{},FACETS[0],('lab','unknown',7,'sense','agent','patient'))[0],'unknown_context')
  for rows in Q:
   for r in observations(H,rows,FACETS,'validate'):
    cue={f:v for f,v in zip(FACETS[1:],r.labels[1:])};pa=infer(owner,a,cue,FACETS[0],r.location,diagnostic=True);ps=infer(owner,s,cue,FACETS[0],r.location,diagnostic=True)
    self.assertEqual(pa[1]is None,ps[1]is None)
    if pa[1] is not None:self.assertAlmostEqual(pa[1].sum(),1)
  forged=dataclasses.replace(a);self.assertRaises(ValueError,infer,owner,forged,{},FACETS[0],a.locations[0])
 def test_reuse_rejected(self):
  owner,C,*_=fixture(15301,'null',n=24,t=24,g=24,h=3);self.assertRaises(ValueError,fit,owner,(C[0],C[0]),FACETS)
 def test_heterogeneous_topology_fit_only(self):
  rng=np.random.default_rng(42);X=[]
  for c in range(3):
   x=rng.integers(0,3,size=(144,6));x[:,2]=(x[:,0]+x[:,1]+c)%3;x[:,5]=(x[:,3]+x[:,4])%3;X.append(x)
  st=choose_topology(X);self.assertTrue(any(len(a)==3 for a,s in st))
  f=_adaptive(X[0],np.vstack(X),st,X[0][:24]);self.assertTrue(all(isinstance(x,Factor)for x in f))
if __name__=='__main__':unittest.main()
