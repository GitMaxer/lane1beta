import unittest,random,math
import torch
from experiments.knowledge_core_unification.yellow.y610.cfast.fast import exact_sha256
from ziwago.organism.trainer_handoff import data_sha256,HandoffError
class Framing(unittest.TestCase):
 def test_types_and_nested_keys(self):
  a=torch.arange(16,dtype=torch.float64).reshape(4,4);b=torch.tensor([0.,-0.,float('nan')],dtype=torch.float32);c=torch.tensor([complex(1,-0.),complex(-0.,2)],dtype=torch.complex64).conj()
  x={('key',2,('β',b'z',None,False,-0.)): [None,True,False,4,-3,0.,-0.,'β',b'xyz',a,a,a.t(),b,c,torch.zeros(0),torch.tensor(7,dtype=torch.int64)],'a':{'a':a}}
  self.assertEqual(exact_sha256(x),data_sha256(x));old=exact_sha256(x);a[1,2]+=1;self.assertNotEqual(old,exact_sha256(x));self.assertEqual(exact_sha256(x),data_sha256(x))
 def test_buffer_boundary_and_large_metadata(self):
  x={'big':b'x'*131080,'unicode':'ü'*50000,'v':{str(i):[i,-i,float(i),('q',bool(i%2))] for i in range(6000)}}
  self.assertEqual(exact_sha256(x),data_sha256(x));self.assertEqual(exact_sha256(dict(reversed(list(x.items())))),data_sha256(x))
 def test_seeded_nested_fuzz(self):
  r=random.Random(609)
  def make(depth):
   a=[None,True,False,0,-12,0.,-0.,float('nan'),float('inf'),'x💡',b'\x00\xff']
   if depth==0:return r.choice(a)
   z=r.randrange(4)
   if z==0:return r.choice(a)
   if z==1:return [make(depth-1) for _ in range(r.randrange(4))]
   if z==2:return tuple(make(depth-1) for _ in range(r.randrange(4)))
   return {('k',i):make(depth-1) for i in range(r.randrange(4))}
  for i in range(500):
   x=make(5);self.assertEqual(exact_sha256(x),data_sha256(x))
 def test_native_omission_and_fail_closed(self):
  x={'a':torch.arange(8),'b':[torch.arange(4),1]};self.assertEqual(exact_sha256(x,omit_paths=[('a',)]),data_sha256(x,omit_paths=[('a',)]))
  with self.assertRaises(HandoffError):exact_sha256({'a':object()})
  with self.assertRaises(HandoffError):exact_sha256({'a':torch.sparse_coo_tensor([[0]],[1.],(2,))})
  with self.assertRaises(HandoffError):exact_sha256(x,omit_paths=[('bad',)])
 def test_explicit_backend_and_subclass_fallback(self):
  self.assertEqual(exact_sha256({'a':torch.arange(8)},return_backend=True)[1],'c_exact')
  class S(str):pass
  class D(dict):pass
  for x in (D({'a':1}),{'a':S('x')},{'a':torch.nn.Parameter(torch.ones(4))}):
   h,b=exact_sha256(x,return_backend=True);self.assertEqual(h,data_sha256(x));self.assertEqual(b,'reference_unsupported')
if __name__=='__main__':unittest.main()
