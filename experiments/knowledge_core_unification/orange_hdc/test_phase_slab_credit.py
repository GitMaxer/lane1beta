import unittest
import torch
from phase_slab_credit import errors,matched_direction,MODES
class PhaseSlab(unittest.TestCase):
 def test_sham_exact_angle_and_stop(self):
  torch.manual_seed(42);e=-torch.softmax(torch.randn(50257),dim=0);e[23]+=1.;x,r=errors(e,23,50256,'ONSET');self.assertAlmostEqual(r['angle'],r['sham_angle'],places=6);self.assertAlmostEqual(float(x['phase_slab'].double().norm()),float(x['sham_slab'].double().norm()),places=6);self.assertFalse(torch.equal(x['phase_slab'],x['sham_slab']));z,_=errors(e,50256,50256,'STOP');self.assertTrue(all(v is e for v in z.values()))
 def test_same_proposed_norm_full_vocab(self):
  torch.manual_seed(7);X=torch.randn((3,516));X=torch.nn.functional.normalize(X,dim=1);x=torch.nn.functional.normalize(torch.randn(516),dim=0);W=torch.zeros((516,50257));W[:,12]=X[0]*.1;w=[dict(feature=X[0],target_col=12,anchor_margin=.1)];e=-torch.softmax(torch.randn(50257),dim=0);e[23]+=1.;norms=[]
  for m in MODES:
   d,q,state,c=matched_direction(x,W,e,.05,w,23,50256,'ONSET',m);norms.append(float(d.double().norm()));self.assertLessEqual(norms[-1],float(x.double().norm())+1e-6)
  self.assertLess(max(norms)-min(norms),1e-6)
