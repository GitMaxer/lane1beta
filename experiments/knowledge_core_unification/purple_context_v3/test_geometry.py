import math,unittest
import torch
import torch.nn.functional as F
from geometry import transform,THETA,LEGACY,MODES
class TestGeometry(unittest.TestCase):
 def setUp(self):
  self.x=F.normalize(torch.arange(1,65,dtype=torch.float32),dim=0);self.a=torch.eye(64)[3];self.b=torch.eye(64)[29]
 def test_angle_and_norm(self):
  for m in MODES:
   for p in (0,1,7):
    y,ok=transform(self.x,self.a,p,m);self.assertTrue(ok)
    self.assertAlmostEqual(float(y.norm()),float(self.x.norm()),places=6)
    self.assertAlmostEqual(float(F.cosine_similarity(y,self.x,dim=0)),math.cos(LEGACY if m=='legacy'else THETA),places=6)
 def test_legacy_context_sham_position_unchanged(self):
  for m in ('legacy','context','sham'):
   self.assertTrue(torch.equal(transform(self.x,self.a,0,m)[0],transform(self.x,self.a,1,m)[0]))
 def test_position_sham_partner_unchanged(self):
  for m in ('position','sham'):
   self.assertTrue(torch.equal(transform(self.x,self.a,0,m)[0],transform(self.x,self.b,0,m)[0]))
 def test_joint_factor(self):
  j0=transform(self.x,self.a,0,'joint')[0];j1=transform(self.x,self.a,1,'joint')[0]
  self.assertAlmostEqual(float(j0@j1),math.cos(THETA)**2,places=6)
  self.assertFalse(torch.equal(j0,transform(self.x,self.b,0,'joint')[0]))
 def test_position_factor(self):
  a=transform(self.x,self.a,0,'position')[0];b=transform(self.x,self.a,1,'position')[0]
  self.assertAlmostEqual(float(a@b),math.cos(2*THETA),places=6)
 def test_bad_vec(self):
  for a in (torch.zeros(64),torch.ones(63),torch.ones(64,dtype=torch.float64),torch.full((64,),float('nan'))):
   with self.assertRaises(ValueError):transform(self.x,a,0,'joint')
 def test_bad_phase(self):
  for p in (-1,True,0.5):
   with self.assertRaises(ValueError):transform(self.x,self.a,p,'joint')
 def test_degenerate_context(self):
  with self.assertRaises(ValueError):transform(self.x,self.x,0,'context')
if __name__=='__main__':unittest.main()
