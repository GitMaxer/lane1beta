import unittest
from dataclasses import replace
import numpy as np
from ..purple_integer_issued_query_jan01.world import make
from ..purple_shared_basis_jan01.codec import Policy,LATTICE,shape
from ..purple_persistent_shared_jan01.body import Body
from ..purple_integer_residual_jan01.decoder import Q,Layout
from ..purple_vector_lattice_jan01.decode import words
from .bitpack import pack,unpack
from .parity import encode,decode,basis,second_coeff
from .transport import candidates
from .audit import derive
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.world={}
  for carrier in ('flat','geo'):
   o,*_=make(27011,96,'correlated',48);b=Body.open(o,Policy(('sense',),27011,carrier,True,lattice_bits=40),4<<20,cache_budget=448<<10 if carrier=='geo'else 0,pair_budget=0,share_metadata=True);cls.world[carrier]=b
  b=cls.world['geo'];x=b.gate.issued;p=max((p for p in x.pages if p.mode==LATTICE),key=lambda p:p.width);_,_,bits=p.metadata(b.gate.policy);cls.l=Layout.from_slots(shape(p.slots,bits),p.width,b.gate.policy.seed)
 def test_generic_exact_signed_extremes_and_random(self):
  rng=np.random.default_rng(42)
  for n in (1,7,16,63,128,256,512):
   for v in (np.zeros(n,dtype=np.int64),np.full(n,-(1<<50),dtype=np.int64),rng.integers(-(1<<50),1<<50,n,dtype=np.int64)):
    self.assertTrue(np.array_equal(unpack(pack(v)),v))
 def test_geometric_low_planes_random_and_extremes(self):
  l=self.l;rng=np.random.default_rng(43)
  for x in (np.zeros(l.r,dtype=np.int64),np.full(l.r,Q,dtype=np.int64),np.full(l.r,-Q,dtype=np.int64),rng.integers(-Q,Q+1,l.r,dtype=np.int64)):
   y=l.forward_int(x);self.assertTrue(np.array_equal(derive(l,x),y%8))
   for planes in (2,3):
    p,m=encode(l,y,planes);self.assertTrue(np.array_equal(decode(l,p),y))
 def test_mod4_nonwalsh_refused(self):
  l=self.l;y=np.zeros(l.width,dtype=np.int64);y[0]=2
  with self.assertRaises(ValueError):encode(l,y,2)
 def test_third_plane_outside_span_refusal(self):
  l=self.l;B=basis(l);found=False
  for i in range(l.width):
   target=np.zeros(l.width,dtype=np.uint8);target[i]=1
   try:second_coeff(l,target)
   except ValueError:
    y=4*target.astype(np.int64)
    with self.assertRaises(ValueError):encode(l,y,3)
    found=True;break
  self.assertTrue(found)
 def test_layout_pin_wrong_layout_refusal(self):
  l=self.l;y=l.forward_int(np.arange(l.r,dtype=np.int64));p,_=encode(l,y,3);bad=replace(l,sign_bits=bytes(len(l.sign_bits)))
  with self.assertRaises(ValueError):decode(bad,p)
 def test_actual_all_lattice_pages_exact_original_bytes(self):
  for carrier,b in self.world.items():
   x=b.gate.issued
   for p in x.pages:
    e,opts,meta,times=candidates(p,b.gate.policy,x.memory.templates)
    self.assertEqual(e.restore('original',opts['original'],b.gate.policy,x.memory.templates),p)
    if p.mode==LATTICE:self.assertIn('generic',opts)
    if carrier=='geo'and p.mode==LATTICE:self.assertIn('geo2',opts);self.assertIn('geo3',opts)
    for k,v in opts.items():self.assertEqual(e.restore(k,v,b.gate.policy,x.memory.templates),p)
 def test_corrupted_transport_never_wrong_page(self):
  b=self.world['geo'];x=b.gate.issued;p=next(p for p in x.pages if p.mode==LATTICE);e,opts,_,_=candidates(p,b.gate.policy,x.memory.templates)
  for k,raw in opts.items():
   if k=='original':continue
   for i in sorted(set([0,3,len(raw)//2,len(raw)-1])):
    bad=bytearray(raw);bad[i]^=1
    try:v=e.restore(k,bytes(bad),b.gate.policy,x.memory.templates)
    except (ValueError,TypeError,IndexError):continue
    self.assertEqual(v,p)
 def test_malformed_packet_refuses(self):
  v=np.arange(128,dtype=np.int64);p=pack(v)
  for q in (p[:1],p[:-1],p+b'x',b'xxx'+p[3:]):
   with self.assertRaises((ValueError,TypeError,IndexError,__import__('zlib').error)):unpack(q)
 def test_independent_actual_inverse_low_plane_derivation(self):
  b=self.world['geo'];x=b.gate.issued
  for p in x.pages:
   if p.mode!=LATTICE:continue
   _,_,bits=p.metadata(b.gate.policy);ss=shape(p.slots,bits);l=Layout.from_slots(ss,p.width,b.gate.policy.seed);y=words(p.payload,p.width);a,inv,_=b.gate.cache.get(ss,p.width,b.gate.policy.seed);r=inv@(y.astype(float)/(np.sqrt(p.width)*Q));z=np.rint(r*Q).astype(np.int64);self.assertTrue(np.array_equal(l.forward_int(z),y));self.assertTrue(np.array_equal(derive(l,z),y%8))
 def test_outer_transport_bound_to_original_page_seal(self):
  b=self.world['geo'];x=b.gate.issued;ps=[p for p in x.pages if p.mode==LATTICE];p=ps[0];e,opts,_,_=candidates(p,b.gate.policy,x.memory.templates);self.assertEqual(len(opts['geo3'])-len(opts['outer3']),32);self.assertEqual(e.restore('outer3',opts['outer3'],b.gate.policy,x.memory.templates),p)
  q=next((v for v in ps[1:]if v.payload!=p.payload),None)
  if q is not None:
   e2,_,_,_=candidates(q,b.gate.policy,x.memory.templates)
   with self.assertRaises((ValueError,TypeError,IndexError)):e2.restore('outer3',opts['outer3'],b.gate.policy,x.memory.templates)
if __name__=='__main__':unittest.main()
