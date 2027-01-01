import os,unittest,ctypes
from dataclasses import replace
from unittest.mock import patch
from collections import Counter
import numpy as np
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_shared_basis_jan01.codec import Policy,LATTICE
from ..purple_cached_adic_transport_jan01.gate import TransportGate
from ..purple_cached_adic_transport_jan01.read import Reader as PythonReader,TOTAL
from ..purple_cached_adic_transport_jan01 import basis
from ..purple_adic_bitplanes_jan01 import adic
from ..purple_native_adic_plan_jan01.read import Reader as DecodeReader
from ..purple_transport_memory_jan01.test_transport import raw_count,original_wire
from . import compiler
from .read import Reader,native_read_batch
def independent(g,width):
    mask=(1<<width)-1;raw=bytearray();r=[]
    for i in range(8):
        p,_,g=adic.step(g,mask);r.append(len(p))
        for col in p:
            for v in col:raw.extend(v.to_bytes(width//8,'little'))
    return tuple(r),bytes(raw)
@unittest.skipUnless(all(os.environ.get(k)for k in('PURPLE_GRAM_LIB','PURPLE_PACKED_LIB','PURPLE_STREAM_WALSH_LIB','PURPLE_ADIC_PLAN_LIB','PURPLE_ADIC_COMPILE_LIB')),'explicit trusted native candidates')
class Tests(unittest.TestCase):
 def make(self,seed=27611,n=48,regime='repeated',c=24,cap=4<<20):
    o,f,p,r=make(seed,n,regime,c);pol=Policy(('sense',),seed,'geo',True,lattice_bits=40);g=TransportGate(o,pol,cap,'adic',cache_budget=TOTAL-(192<<10),pair_budget=0,read_mode='cached',basis_budget=192<<10,basis_storage='zlib');return g,f,p,r
 def test_native_all_actual_plan_bytes(self):
    seen=set()
    for seed,n,regime,c in ((27611,48,'repeated',24),(27613,128,'unstructured',64)):
        g,*_=self.make(seed,n,regime,c)
        for p in g.issued.pages:
            if p.kind!='adic8':continue
            l=p.envelope().layout(g.policy);seen.add(l.width);self.assertEqual(compiler.compile(l,8),basis.compile(l,8))
    self.assertEqual(seen,{256,512})
 def test_independent_arbitrary_modular_generators(self):
    rng=np.random.default_rng(42)
    for width in(256,512):
      for n in(2,16,64,128):
        g=[tuple(int.from_bytes(rng.bytes(width//8),'little')for _ in range(8))for _ in range(n)]
        self.assertEqual(compiler.compile_raw(g,width),independent(g,width))
        # Deliberately dependent parity and duplicates; later plane lifts.
        g=[(0,)+z[1:] if i%2 else z for i,z in enumerate(g)];g[1]=g[0]
        self.assertEqual(compiler.compile_raw(g,width),independent(g,width))
 def test_maximum_workspace_zero_and_dependent_generators(self):
    rng=np.random.default_rng(128);width=512;g=[(0,)*8 for _ in range(width)];self.assertEqual(compiler.compile_raw(g,width),((0,)*8,b''))
    # Full workspace/output bounds, highly dependent parity with higher lifts.
    base=[tuple(int.from_bytes(rng.bytes(width//8),'little')for _ in range(8))for _ in range(32)];g=[base[i%len(base)]for i in range(width)];self.assertEqual(compiler.compile_raw(g,width),independent(g,width))
 def test_c_shape_fail_closed_no_output_write(self):
    g,*_=self.make();p=next(p for p in g.issued.pages if p.kind=='adic8');l=p.envelope().layout(g.policy);z=adic.generators(l,8);n,w,b=compiler.sizes(l.width,l.r);raw=b''.join(v.to_bytes(l.width//8,'little')for c in z for v in c);out=np.full(b,173,np.uint8);work=np.empty(w,np.uint64);r=(ctypes.c_uint16*8)();written=ctypes.c_size_t(0);_,f,_=compiler._load(os.environ[compiler.LIB_ENV]);a=ctypes.c_char_p(raw);o=ctypes.c_void_p(out.ctypes.data);q=ctypes.c_void_p(work.ctypes.data);p0=ctypes.byref(written)
    for args in ((a,n-1,o,b,r,8,q,w,p0,l.width,8,l.r),(a,n,o,b-1,r,8,q,w,p0,l.width,8,l.r),(a,n,o,b,r,7,q,w,p0,l.width,8,l.r),(a,n,o,b,r,8,q,w-1,p0,l.width,8,l.r),(a,n,o,b,r,8,q,w,p0,128,8,l.r),(a,n,o,b,r,8,q,w,p0,l.width,7,l.r),(a,n,o,b,r,8,q,w,p0,l.width,8,l.width+1)):
        self.assertNotEqual(f(*args),0);self.assertTrue(np.all(out==173));self.assertEqual(written.value,0)
    self.assertEqual(f(a,n,o,b,r,8,q,w,p0,l.width,8,l.r),0);self.assertEqual((tuple(r),out[:written.value].tobytes()),independent(z,l.width))
 def test_actual_cache_native_compile_and_prior_same_source(self):
    aa=[self.make(seed=27615,n=96,regime='correlated',c=48)[0]for _ in range(3)];readers=[Reader(aa[0]),DecodeReader(aa[1]),PythonReader(aa[2])];ks=tuple(aa[0].issued.memory._index)
    for _ in range(3):
        v=[r.read_batch(g.issued,ks)for r,g in zip(readers,aa)];self.assertEqual(v[0],v[1]);self.assertEqual(v[0],v[2]);self.assertTrue(all(s=='recovered'for s,_ in v[0]))
    self.assertTrue(all(g.issued.memory.wire()==aa[0].issued.memory.wire()and g.owner.dumps()==aa[0].owner.dumps()and original_wire(g.issued)==original_wire(aa[0].issued)and raw_count(g)==0 for g in aa))
    self.assertGreater(aa[0].basis.stats['native_compile_calls'],0);self.assertEqual(aa[0].basis.stats['native_compile_calls'],aa[0].basis.stats['builds']);self.assertLessEqual(readers[0].accounting()['combined_aux_charged'],TOTAL)
 def test_faulty_native_compile_caught_by_independent_current_y(self):
    g,*_=self.make();r=Reader(g);p=next(p for p in g.issued.pages if p.kind=='adic8');ks=(p.slots[0].key,);l=p.envelope().layout(g.policy);z=basis.compile(l,8);raw=bytes(len(z.raw));fake=replace(z,raw=raw,pin=basis.plan_pin(z.layout_pin,z.w,z.k,z.ranks,raw));self.assertTrue(fake.intact(l,8))
    with patch('experiments.knowledge_core_unification.purple_native_adic_compile_jan01.compiler.compile',return_value=fake):out=r.read_batch(g.issued,ks)
    self.assertTrue(all(s=='recovered'for s,_ in out));self.assertEqual(g.stats.get('direct_digest_verified',0),0);self.assertEqual(g.stats['direct_fallback'],1);self.assertGreater(g.stats['restore_calls'],0)
 def test_unavailable_native_compile_python_exact_fallback(self):
    g,*_=self.make();r=Reader(g);p=next(p for p in g.issued.pages if p.kind=='adic8');ks=(p.slots[0].key,)
    with patch.dict(os.environ,{compiler.LIB_ENV:''}):out=r.read_batch(g.issued,ks)
    self.assertTrue(all(s=='recovered'for s,_ in out));self.assertEqual(g.basis.stats['native_compile_fallback'],1);self.assertEqual(g.stats['direct_digest_verified'],1);self.assertEqual(g.stats.get('direct_fallback',0),0)
 def test_actual_source_revision_and_stale(self):
    a,f,p,r0=self.make(seed=27619);b,*_=self.make(seed=27619);r=Reader(a);q=DecodeReader(b);old=a.issued;n=len(a.owner._journal);ks=tuple(old.memory._index);ops=next(op for name,op in operations(f,p,r0)if name=='revision')
    self.assertEqual(r.read_batch(old,ks),q.read_batch(b.issued,ks));x=r.controlled(lambda:a.write(ops));y=q.controlled(lambda:b.write(ops));self.assertEqual(x.status,y.status);self.assertEqual(a.issued.memory.wire(),b.issued.memory.wire());self.assertEqual(a.owner.dumps(),b.owner.dumps());self.assertEqual(len(a.owner._journal)-n,len(ops));self.assertFalse(old.current());self.assertEqual(r.read_batch(old,(ks[0],)),(('stale_or_pending',None),));self.assertEqual(r.read_batch(a.issued,ks),q.read_batch(b.issued,ks))
 def test_source_only_epoch_retires_old_and_pending_no_native(self):
    a,f,p,r0=self.make();r=Reader(a);old=a.issued;ops=next(o for name,o in operations(f,p,r0)if name=='weak_witness');c=r.controlled(lambda:a.write(ops));self.assertEqual(c.status,'source_and_memory_current');self.assertEqual(a.issued.generation,old.generation);self.assertNotEqual(a.issued.transport_root,old.transport_root);self.assertFalse(old.current())
    b,*_=self.make();cap=b.allocation()['combined'];q,*_=self.make(cap=cap);rr=Reader(q);old=q.issued;u=rr.controlled(lambda:q.write(ops));self.assertEqual(u.status,'source_committed_memory_pending');n=q.basis.stats.get('native_compile_calls',0);self.assertEqual(rr.read_batch(old,(old.pages[0].slots[0].key,)),(('stale_or_pending',None),));self.assertEqual(q.basis.stats.get('native_compile_calls',0),n)
 def test_uncontrolled_native_compile_no_source_authority(self):
    g,*_=self.make();r=Reader(g);x=g.issued
    with self.assertRaises(ValueError):native_read_batch(x,(x.pages[0].slots[0].key,))
if __name__=='__main__':unittest.main()
