import unittest,numpy as np,torch
from native_workpoint import aggregate,compare,FRACTION
from calibrated_operating_point import envelope,choose
from tonic_operating_point import partial_drive,apply
from ziwago.core.dendrite import DendriticTree

class Workpoint(unittest.TestCase):
 def row(self,tick,raw,target,applied,spike,margin=None):
  a=lambda v:np.asarray([v],dtype=np.float32)
  s=a(spike);m=a(margin or [-1,1]);return dict(tick=tick,elapsed=tick,zone=0,pos=0,role='object',record='test',changed=True,raw=a(raw),target=a(target),y=a(applied),margin=m,open=np.ones_like(s,dtype=bool),supra=m>0,emitted=s,plateau=0,energy=a([1,1]))
 def test_noop_vs_spike_identity(self):
  r=self.row(1,[2,2],[1,1],[1,1],[0,1]);u=self.row(1,[2,2],[1,1],[1,1],[1,0],[1,-1]);x=compare([r],[r]);self.assertEqual(x['spike_cells'],0);self.assertTrue(x['prefix4_exact']);x=compare([r],[u]);self.assertEqual(x['spike_cells'],2);self.assertEqual(x['raw_supra_cells'],2);self.assertTrue(x['first_spike_prefix_mass_exact'])
 def test_first_spike_requires_entire_prefix_mass(self):
  r=self.row(1,[2,2],[1,1],[1,1],[0,1]);u=self.row(1,[2,2],[1,1],[1,2],[0,1]);s=self.row(2,[2,2],[1,1],[1,1],[0,1]);v=self.row(2,[2,2],[1,1],[1,1],[1,0]);self.assertFalse(compare([r,s],[u,v])['first_spike_prefix_mass_exact'])
 def test_component_partial_conditional_mass(self):
  tree=DendriticTree(128,128,n_branch=7,seed=1);x=torch.randn(1,128)*.1;z=torch.zeros(1,128);ap=z-70;raw=tree.step(x,z,apical_potential=ap);goal=partial_drive(tree,ap,FRACTION)
  self.assertTrue((goal<=raw).all());self.assertTrue((goal>=0).all());p=torch.randperm(128)
  for mode in ('partial','proportional','permuted'):
   target=apply(raw,goal,p,mode);self.assertLessEqual(float((target.double().sum(-1)-goal.double().sum(-1)).abs().max()),1e-5)
 def test_aggregate_tracks_per_slot_error(self):
  r=self.row(1,[2,2],[1,1],[1,2],[0,1]);a=aggregate([r]);self.assertEqual(a['max_conditional_error'],1);self.assertEqual(a['emitted'],1)

 def test_phase_refuses_shift_even_with_same_total(self):
  a={'spike':torch.tensor([[[1.,0.],[0.,0.]]])};b={'spike':torch.tensor([[[0.,0.],[1.,0.]]])};self.assertTrue(envelope(b,a)['passed']);self.assertFalse(envelope(b,a,True)['passed']);self.assertTrue(envelope(a,a,True)['passed'])
 def test_no_calibration_override(self):
  self.assertEqual(choose([{'fraction':.5,'fit':{'passed':True},'cal':{'passed':False}},{'fraction':.25,'fit':{'passed':True},'cal':{'passed':True}}]),.25)

if __name__=='__main__':unittest.main()
