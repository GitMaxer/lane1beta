import unittest
import torch
from absolute_onset import score,G,P
from live_cross import cross
class CrossTests(unittest.TestCase):
 def test_joint_only_failure(self):
  ids=list(range(50257));w0=torch.zeros(2,50257);w1=w0.clone();x0=torch.tensor([1.,0.]);x1=torch.tensor([1.,1.]);w0[:,G]=torch.tensor([1.,.4]);w0[:,P]=torch.tensor([.5,.5]);w1[:,G]=torch.tensor([1.,.1]);w1[:,P]=torch.tensor([.8,.5]);r0=score(ids,x0@w0,G);r1=score(ids,x1@w1,G);r=cross(ids,w0,w1,x0,x1,G,r0,r1)
  self.assertTrue(all(x['margin']>0 for x in r['cross'][:3]));self.assertLess(r['cross'][3]['margin'],0);self.assertAlmostEqual(r['W_only']+r['read_only']+r['interaction'],r['delta'])
 def test_reject_mismatch(self):
  ids=list(range(50257));w=torch.zeros(2,50257);x=torch.ones(2);r=score(ids,x@w,G);r['logit_sha']='bad'
  with self.assertRaises(AssertionError):cross(ids,w,w,x,x,G,r,r)
if __name__=='__main__':unittest.main()
