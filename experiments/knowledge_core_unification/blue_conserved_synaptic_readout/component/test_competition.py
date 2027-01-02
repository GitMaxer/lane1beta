import unittest
import numpy as np,torch
from branch_competition import compete,MODES
from mesh_event_integration import MeshTape,encode,compare

class Branch(unittest.TestCase):
 def setUp(self):
  g=torch.Generator().manual_seed(7);self.raw=torch.rand(4,64,generator=g)+.5;self.history=torch.rand(4,4,64,7,generator=g);self.alpha=torch.rand(64,7,generator=g)+.5;self.margin=torch.randn(4,64,generator=g);self.energy=torch.rand(4,64,generator=g)*.35+.65;self.refr=torch.zeros(4,64);self.refr[:,0]=2;self.perm=torch.randperm(64,generator=g)
 def test_exact_conditional_budget(self):
  ds=[]
  for mode in MODES[1:]:
   y,b,r=compete(self.raw,self.history,self.alpha,self.margin,self.energy,self.refr,self.perm,mode);self.assertTrue(torch.equal(y[:,0],self.raw[:,0]));torch.testing.assert_close(y.sum(-1),self.raw.sum(-1),rtol=1e-6,atol=1e-6);torch.testing.assert_close((y-self.raw).norm(dim=-1,keepdim=True),b,atol=1e-6,rtol=1e-6);ds.append(b)
  for d in ds[1:]:self.assertTrue(torch.equal(d,ds[0]))
 def test_all_low_energy_abstain(self):
  y,b,_=compete(self.raw,self.history,self.alpha,self.margin,torch.zeros_like(self.energy),self.refr,self.perm,'gated_slope');self.assertTrue(torch.equal(y,self.raw));self.assertFalse(b.any())
 def test_refractory_and_unchanged_stock(self):
  y,b,_=compete(self.raw,self.history,self.alpha,self.margin,self.energy,self.refr,self.perm,'stock');self.assertTrue(torch.equal(y,self.raw));self.assertTrue((b>0).all())
 def test_no_hidden_nan_or_permutation(self):
  with self.assertRaises(ValueError):compete(self.raw,self.history,self.alpha,self.margin*torch.nan,self.energy,self.refr,self.perm,'gated_slope')
  with self.assertRaises(ValueError):compete(self.raw,self.history,self.alpha,self.margin,self.energy,self.refr,torch.zeros(64,dtype=torch.long),'gated_slope')
class Mesh(unittest.TestCase):
 def setUp(self):
  g=np.random.default_rng(42);self.x=g.random((8,32));self.tags=g.integers(-2,2,(8,32));self.tags[self.tags==-1]=-2
 def test_width_no_final_change(self):
  a,_=encode(self.x,self.tags);self.assertTrue(np.array_equal(a['final'],self.x[-1]));self.assertTrue(all(v.shape==(32,) for v in a.values()))
 def test_interior_order_no_final_or_mean_change(self):
  i=[0,1,2,3,6,5,4,7];a,_=encode(self.x,self.tags);b,_=encode(self.x[i],self.tags[i]);self.assertTrue(compare(a['final'],b['final'])['exact']);self.assertFalse(compare(a['mean'],b['mean'])['material']);self.assertTrue(compare(a['moment'],b['moment'])['material'])
 def test_zone_is_not_recurrence(self):
  tags=np.full((8,32),-2,dtype=np.int64);a,(n,r)=encode(self.x,tags);self.assertEqual(n,0);self.assertEqual(r,256);self.assertTrue(np.array_equal(a['direct'],a['mean']));self.assertTrue(np.array_equal(a['zonal'],a['mean']))
 def test_clock_and_tag_checks(self):
  m=MeshTape(32,2,2);m.add(10,self.x[0],self.tags[0]);
  with self.assertRaises(ValueError):m.add(12,self.x[0],self.tags[0])
  with self.assertRaises(ValueError):m.add(11,self.x[0],np.full(32,-1))
  with self.assertRaises(ValueError):m.finish()
if __name__=='__main__':unittest.main()
