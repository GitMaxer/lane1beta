import unittest,numpy as np,torch
from blue_contact_native.native_contact import Tissue,Source,panel,realize,collision,T,contact_mask,AGNEncoder
from blue_contact_native.upstream.conductance import AGDConductance

class TestContact(unittest.TestCase):
 def test_source_disjoint(self):
  c,a,b,h=panel(16601);self.assertEqual(len(set(a+b+h)),len(a+b+h));self.assertTrue(all(x[0]==y[1] and x[1]==y[0] and x[2]==y[2] for x,y in zip(h[::2],h[1::2])))
 def test_native_shape_and_dose(self):
  tissue=Tissue(16601,2);m=contact_mask(tissue.tree);s=Source(16601,m);c,_,_,h=panel(16601);x,t,p,d=s.frame(c,h[0]);a,delta,da=realize(x,t,d,m);b,_,db=realize(x,p,d,m)
  self.assertLess(abs(da-db),1e-6);self.assertFalse(np.any(delta[~m]));out,r=tissue.tick(torch.from_numpy(np.stack([a,b])));self.assertEqual(r['raw'].shape,(2,7));self.assertEqual(r['spikes'].shape,(2,128));self.assertEqual(tissue.clock,1)
 def test_exact_native_collision(self):
  r=collision(16601);self.assertTrue(r['found']);self.assertGreater(r['distinct_contact_l2'],0);self.assertTrue(all(v==T for v in r['exact_equal_ticks'].values()))
 def test_freeze_and_chart(self):
  tissue=Tissue(16601,1);m=contact_mask(tissue.tree);s=Source(16601,m);c,_,_,h=panel(16601);base,typed,flat,d=s.frame(c,h[0]);ctrl=AGDConductance(m);before=ctrl.digest;self.assertTrue(np.array_equal(typed,ctrl.modulate(typed)));self.assertEqual(before,ctrl.digest)
if __name__=='__main__':unittest.main()
