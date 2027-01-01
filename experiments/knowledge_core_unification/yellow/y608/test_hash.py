import unittest
import torch
from experiments.knowledge_core_unification.yellow.y608.exact_hash import exact_sha256
from ziwago.organism.trainer_handoff import data_sha256,HandoffError
class Exact(unittest.TestCase):
 def test_types_alias_signed_zero_and_strides(self):
  a=torch.arange(16,dtype=torch.float64).reshape(4,4);b=torch.tensor([0.,-0.,float('nan')],dtype=torch.float32);c=torch.tensor([complex(1,-0.),complex(-0.,2)],dtype=torch.complex64).conj()
  x={('key',2):[None,True,False,4,-3,0.,-0.,'β',b'xyz',a,a,a.t(),b,c,torch.zeros(0),torch.tensor(7,dtype=torch.int64)],'a':{'a':a}}
  for n in (1,2):self.assertEqual(exact_sha256(x,workers=n),data_sha256(x))
  old=exact_sha256(x);a[1,2]+=1;self.assertNotEqual(old,exact_sha256(x));self.assertEqual(exact_sha256(x),data_sha256(x))
 def test_parallel_actual_large_and_alias_mutation(self):
  a=torch.arange(5_000_000,dtype=torch.float32);b=torch.ones_like(a);x={'a':a,'alias':a,'b':b,'small':a[:7]};old=exact_sha256(x);self.assertEqual(old,data_sha256(x));a[223]+=4;self.assertNotEqual(old,exact_sha256(x));self.assertEqual(exact_sha256(x),data_sha256(x))
 def test_omissions_and_bad_values(self):
  a=torch.arange(8);x={'a':a,'b':[a,1]};self.assertEqual(exact_sha256(x,omit_paths=[('a',)]),data_sha256(x,omit_paths=[('a',)]))
  for bad in ([('bad',)],[('b',1)]):
   with self.assertRaises(HandoffError):exact_sha256(x,omit_paths=bad)
  with self.assertRaises(HandoffError):exact_sha256({'a':object()})
  with self.assertRaises(ValueError):exact_sha256(x,workers=4)
 def test_distinct_nan_payload_and_signed_zero(self):
  x=torch.tensor([0x7fc00001,0x7fc00002,-2147483648,0],dtype=torch.int32).view(torch.float32)
  self.assertEqual(exact_sha256(x),data_sha256(x));a=exact_sha256(x);x.view(torch.int32)[0]=0x7fc00003;self.assertNotEqual(a,exact_sha256(x))
if __name__=='__main__':unittest.main()
