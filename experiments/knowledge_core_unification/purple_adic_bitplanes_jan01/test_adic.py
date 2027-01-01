import unittest
from dataclasses import replace
import numpy as np
from ..purple_integer_issued_query_jan01.world import make
from ..purple_shared_basis_jan01.codec import Policy,LATTICE,shape
from ..purple_persistent_shared_jan01.body import Body
from ..purple_integer_residual_jan01.decoder import Q,Layout
from ..purple_vector_lattice_jan01.decode import words
from ..purple_direct_transport_jan01.bitset import array
from .adic import *
from .transport import candidates as transports,restore
def integer_planes(a,k,w):
    return sum(array(v,w).astype(np.int64)<<i for i,v in enumerate(a))
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
    o,*_=make(27311,96,'correlated',48);cls.b=Body.open(o,Policy(('sense',),27311,'geo',True,lattice_bits=40),4<<20,cache_budget=448<<10,pair_budget=0,share_metadata=True);x=cls.b.gate.issued
    cls.ps=[p for p in x.pages if p.mode==LATTICE];cls.ls=[]
    for p in cls.ps:
        _,_,bits=p.metadata(cls.b.gate.policy);cls.ls.append(Layout.from_slots(shape(p.slots,bits),p.width,cls.b.gate.policy.seed))
 def test_bitplane_arithmetic(self):
    rng=np.random.default_rng(42)
    for w in(256,512):
        for k in PLANES:
            x=rng.integers(0,1<<k,w,dtype=np.int64);y=rng.integers(0,1<<k,w,dtype=np.int64);a=planes(x,k);b=planes(y,k);m=(1<<w)-1
            self.assertTrue(np.array_equal(integer_planes(adds(a,b,m),k,w),(x+y)%(1<<k)))
            self.assertTrue(np.array_equal(integer_planes(subs(a,b,m),k,w),(x-y)%(1<<k)))
 def test_independent_generator_columns(self):
    # Independent existing integer Walsh forward on each coordinate axis.
    for l in self.ls:
        for i,g in enumerate(generators(l,8)):
            x=np.zeros(l.r,dtype=np.int64);x[i]=1;target=(l.forward_int(x)//2)%256
            self.assertTrue(np.array_equal(integer_planes(g,8,l.width),target))
 def test_prefix_and_exact_reconstruction_extremes(self):
    rng=np.random.default_rng(43)
    for l in self.ls:
        for x in (np.zeros(l.r,dtype=np.int64),np.full(l.r,Q,dtype=np.int64),np.full(l.r,-Q,dtype=np.int64),rng.integers(-Q,Q+1,l.r,dtype=np.int64)):
            y=l.forward_int(x);res=image_encode(l,y)
            for k,(b,r) in res.items():
                self.assertEqual(image_encode(l,y,k)[k],(b,r));v,s=image_decode(l,k,b);self.assertEqual(r,s);self.assertTrue(np.array_equal(v,(y//2)%(1<<k)))
 def test_every_packet_exact(self):
    rng=np.random.default_rng(44)
    for l in self.ls:
        y=l.forward_int(rng.integers(-Q,Q+1,l.r,dtype=np.int64));packets,meta=candidates(l,y)
        for k,p in packets.items():self.assertTrue(np.array_equal(decode(l,p),y))
 def test_outside_image_and_malformed(self):
    l=self.ls[0];y=np.zeros(l.width,dtype=np.int64);y[0]=2
    with self.assertRaises(ValueError):image_encode(l,y)
    y[0]=1
    with self.assertRaises(ValueError):image_encode(l,y)
    p=candidates(l,l.forward_int(np.arange(l.r,dtype=np.int64)))[0][8]
    for q in (p[:1],p[:-1],p+b'x',b'xxx'+p[3:],p[:4]+b'\xff\xff'+p[6:]):
        with self.assertRaises((ValueError,TypeError,IndexError)):decode(l,q)
 def test_independent_actual_original_page(self):
    b=self.b;d=b.gate.issued.memory.templates
    for p in self.ps:
        e,opts,_,_=transports(p,b.gate.policy,d)
        self.assertEqual(sum(k.startswith('adic')for k in opts),len(PLANES))
        for k,v in opts.items():
            if k.startswith('adic'):self.assertEqual(restore(e,v,b.gate.policy,d),p)
 def test_corruption_original_seal(self):
    b=self.b;p=self.ps[0];d=b.gate.issued.memory.templates;e,opts,_,_=transports(p,b.gate.policy,d)
    for k,v in opts.items():
        if not k.startswith('adic'):continue
        for i in sorted(set([0,3,len(v)//2,len(v)-1])):
            q=bytearray(v);q[i]^=1
            try:r=restore(e,bytes(q),b.gate.policy,d)
            except (ValueError,TypeError,IndexError,OverflowError):continue
            self.assertEqual(r,p)
 def test_exhaustive_small_image_cosets(self):
    from itertools import product
    rng=np.random.default_rng(128);w=5;k=3;m=(1<<w)-1;mod=1<<k
    for _ in range(20):
        a=rng.integers(0,mod,(w,3),dtype=np.int64);g=[planes(a[:,i],k)for i in range(a.shape[1])]
        # packbits trailing padding is zero; compare generated image set using independent integer dot products
        images={tuple((a@np.array(x,dtype=np.int64))%mod)for x in product(range(mod),repeat=3)}
        levels=[];g0=g
        for i in range(k):
            p,piv,g0=step(g0,m);levels.append((p,piv))
        ranks=[len(p)for p,_ in levels];self.assertEqual(len(images),1<<sum(ranks))
        # Every descriptor maps to an image and these are all distinct.
        reconstructed=set()
        for cs in product(*(range(1<<r)for r in ranks)):
            out=(0,)*k
            for i,(co,(p,_))in enumerate(zip(cs,levels)):out=adds(out,(0,)*i+selected(p,co,k-i,m),m)
            reconstructed.add(tuple(sum(((b>>j)&1)<<i for i,b in enumerate(out))for j in range(w)))
        self.assertEqual(reconstructed,images)
 def test_later_plane_nonmember_refused(self):
    l=self.ls[0]
    for k in PLANES:
        y=np.zeros(l.width,dtype=np.int64);y[0]=1<<k
        with self.assertRaises(ValueError):image_encode(l,y,8)
 def test_bounded_workspace(self):
    for l in self.ls:self.assertLess(work_bound(l,8),4<<20)
if __name__=='__main__':unittest.main()
