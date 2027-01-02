import unittest,numpy as np,torch
from limit import make,rank,rank_panel,physical_witness,collision_pair,normalize
from contrast_learning import fit_directions,ANGLE
from retention import protected
from temporal_physics import one
try:
    from experiments.knowledge_core_unification.adaptive_geometric_neurodynamics.contact_transport import ContactProjector
except ModuleNotFoundError:  # standalone exact-source development checkout
    from blue_contact_upstream.contact_transport import ContactProjector
class Limits(unittest.TestCase):
 def test_actual_mask_and_rank(self):
  tree,mask=make(15901);self.assertEqual(mask.shape,(7,64));self.assertTrue(np.all(mask.sum(0)==1));r,p=rank_panel(tree,mask,15901)
  self.assertEqual(r[0]['balanced']['contact_rank'],64);self.assertEqual(r[0]['balanced']['weighted_branch_rank'],7)
  for z in r:
   self.assertEqual(z['repeat']['contact_rank'],64);self.assertEqual(z['repeat']['weighted_branch_rank'],7)
   self.assertLessEqual(z['balanced']['weighted_branch_rank'],z['somatic_route_upper']);self.assertLessEqual(z['balanced']['contact_rank'],z['contact_upper'])
 def test_exact_paired_contact_collision(self):
  tree,mask=make(15907);p=ContactProjector(mask,100)
  for b in range(7):
   x,y,i,j=collision_pair(p,b);self.assertNotEqual(i,j);a=np.zeros((7,64),np.float32);c=a.copy();a[b]=x;c[b]=y;f=p.project(a);g=p.project(c);self.assertEqual(f.values.tobytes(),g.values.tobytes());self.assertEqual(f.source_squared_norm,g.source_squared_norm)
 def test_actual_branch_witness(self):
  tree,mask=make(15913);p=ContactProjector(mask,100);r=physical_witness(tree,[p]);self.assertEqual(len(r),7);self.assertTrue(all(x['tree_out_equal'] and x['branch_v_equal'] and x['matched_dose'] for x in r));self.assertTrue(any(x['secondary_contact_null'] and x['secondary_contact_null']['tree_out_equal'] for x in r))
 def test_normalization_preserves_sparse_support(self):
  _,mask=make(15919);p=ContactProjector(mask,101);x=np.eye(7,64,dtype=np.float32);f=p.project(x);y=normalize(f,p);self.assertEqual(np.count_nonzero(y),7);np.testing.assert_allclose(np.dot(y,y),7,atol=1e-6)
 def test_equal_norm_equal_update(self):
  rng=np.random.default_rng(42);x=rng.normal(size=(80,9));p=np.arange(80).reshape(-1,2);w=rng.normal(size=9);ws=fit_directions(x,p,w,8);ds=[np.linalg.norm(v-w) for k,v in ws.items() if k!='stock'];self.assertLess(max(ds)-min(ds),1e-12);self.assertTrue(all(abs(np.linalg.norm(v)-np.linalg.norm(w))<1e-12 for v in ws.values()))
 def test_guard_preserves_old_projection_and_dose(self):
  rng=np.random.default_rng(7);w=rng.normal(size=9);p=rng.normal(size=9);p/=np.linalg.norm(p);x=rng.normal(size=(80,9));d=fit_directions(x,np.arange(80).reshape(-1,2),w,2)['structural'];v,ok=protected(w,d,p);self.assertTrue(ok);self.assertLess(abs(p@(v-w)),1e-12);self.assertAlmostEqual(np.linalg.norm(v-w),np.linalg.norm(d-w),places=12);self.assertAlmostEqual(np.linalg.norm(v),np.linalg.norm(w),places=12)
 def test_first_wave_exact_and_repeat_null(self):
  r=one(15941,0,'repeat',.1);v=one(15941,0,'rotating',.1);self.assertTrue(all(x['contact_diff']==0 and x['spike_identity']==0 for x in r['rows']));self.assertEqual(v['rows'][0]['contact_diff'],0);self.assertTrue(any(x['weighted_diff']>1e-7 for x in v['rows']));self.assertTrue(all(x['contacts']==[7,7] and abs(x['energy'][0]-x['energy'][1])<1e-8 for x in v['rows']))
if __name__=='__main__':unittest.main()
