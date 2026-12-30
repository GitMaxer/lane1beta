import unittest
import torch
from peer_slab_credit import direction,MODES
class Slab(unittest.TestCase):
 def test_actual_vocabulary_synthetic_W(self):
  g=torch.Generator().manual_seed(7);X=torch.randn((4,516),generator=g);X=X/X.norm(dim=1,keepdim=True);W=torch.randn(516,50257,generator=g)*.001
  for i in range(4):W[:,i]=X[i]*.1
  e=-torch.full((50257,),1/50257);e[8]+=1.;x=X[0]+X[1]*.5;w=[dict(feature=X[i],target_col=i,anchor_margin=.05)for i in range(4)]
  cert={}
  for mode in MODES:
   v,c,state=direction(x,W,e,.2,w,mode);cert[mode]=c;self.assertLessEqual(float(v.double().norm()),float(x.double().norm())*(1+1e-6));self.assertEqual(c['positive'],4)
   if mode in('slab_current_projection','slab_protected'):self.assertGreaterEqual(c['ideal_floor_slack'],-2.1e-7)
  self.assertAlmostEqual(cert['slab_protected']['candidate_norm'],cert['slab_sham']['candidate_norm'],places=6)
