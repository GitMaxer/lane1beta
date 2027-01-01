import os,unittest,ctypes
from unittest.mock import patch
from collections import Counter
import numpy as np
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_shared_basis_jan01.codec import Policy,LATTICE
from ..purple_cached_adic_transport_jan01.gate import TransportGate
from ..purple_cached_adic_transport_jan01.read import Reader as PriorReader,TOTAL
from ..purple_cached_adic_transport_jan01 import basis
from ..purple_adic_bitplanes_jan01 import adic
from ..purple_transport_memory_jan01.test_transport import raw_count,original_wire
from . import kernel
from .read import Reader,native_read_batch
@unittest.skipUnless(all(os.environ.get(k)for k in('PURPLE_GRAM_LIB','PURPLE_PACKED_LIB','PURPLE_STREAM_WALSH_LIB','PURPLE_ADIC_PLAN_LIB')),'explicit trusted native candidates')
class Tests(unittest.TestCase):
 def make(self,seed=27511,n=48,regime='repeated',c=24,cap=4<<20):
    o,f,p,r=make(seed,n,regime,c);pol=Policy(('sense',),seed,'geo',True,lattice_bits=40);g=TransportGate(o,pol,cap,'adic',cache_budget=TOTAL-(192<<10),pair_budget=0,read_mode='cached',basis_budget=192<<10,basis_storage='zlib');return g,f,p,r
 def test_native_all_actual_and_arbitrary_descriptors(self):
    rng=np.random.default_rng(42);seen=set()
    for seed,n,regime,c in ((27511,48,'repeated',24),(27513,128,'unstructured',64)):
        g,*_=self.make(seed,n,regime,c)
        for p in g.issued.pages:
            if p.kind!='adic8':continue
            l=p.envelope().layout(g.policy);seen.add(l.width);z=basis.compile(l,8);n0=int.from_bytes(p.packet[4:6],'little');d=p.packet[6:6+n0];self.assertTrue(np.array_equal(kernel.decode_residue(z,l,d),basis.decode_residue(z,l,d)))
            y=adic.decode(l,p.packet);self.assertTrue(np.array_equal(kernel.decode_residue(z,l,d),(y//2)%256));bits=sum(z.ranks)
            for _ in range(10):
                dd=np.packbits(rng.integers(0,2,bits,dtype=np.uint8),bitorder='little').tobytes();self.assertTrue(np.array_equal(kernel.decode_residue(z,l,dd),basis.decode_residue(z,l,dd)))
    self.assertEqual(seen,{256,512})
 def test_c_shape_fail_closed_no_output_write(self):
    g,*_=self.make();p=next(p for p in g.issued.pages if p.kind=='adic8');l=p.envelope().layout(g.policy);z=basis.compile(l,8);n=int.from_bytes(p.packet[4:6],'little');d=p.packet[6:6+n];_,f,_=kernel._load(os.environ[kernel.LIB_ENV]);r=(ctypes.c_uint16*8)(*z.ranks);out=np.full(l.width,177,np.uint8);a=ctypes.c_char_p(z.raw);b=ctypes.c_char_p(d);q=ctypes.c_void_p(out.ctypes.data)
    for args in ((a,len(z.raw)-1,r,8,b,len(d),q,l.width,l.width,8),(a,len(z.raw),r,7,b,len(d),q,l.width,l.width,8),(a,len(z.raw),r,8,b,len(d),q,l.width-1,l.width,8),(a,len(z.raw),r,8,b,len(d)-1,q,l.width,l.width,8),(a,len(z.raw),r,8,b,len(d),q,l.width,128,8),(a,len(z.raw),r,8,b,len(d),q,l.width,l.width,9)):
        self.assertNotEqual(f(*args),0);self.assertTrue(np.all(out==177))
    self.assertEqual(f(a,len(z.raw),r,8,b,len(d),q,l.width,l.width,8),0);self.assertTrue(np.array_equal(out,basis.decode_residue(z,l,d)))
 def test_actual_native_and_prior_identical_current_wire_and_fields(self):
    a,*_=self.make(seed=27515,n=96,regime='correlated',c=48);b,*_=self.make(seed=27515,n=96,regime='correlated',c=48);r=Reader(a);q=PriorReader(b);ks=tuple(a.issued.memory._index)
    self.assertEqual(a.issued.memory.wire(),b.issued.memory.wire());self.assertEqual(original_wire(a.issued),original_wire(b.issued));self.assertEqual(a.owner.dumps(),b.owner.dumps())
    for _ in range(3):self.assertEqual(r.read_batch(a.issued,ks),q.read_batch(b.issued,ks))
    self.assertGreater(a.stats['native_residue_calls'],0);self.assertEqual(a.stats['direct_digest_verified'],b.stats['direct_digest_verified']);self.assertEqual(raw_count(a),0);self.assertLessEqual(r.accounting()['combined_aux_charged'],TOTAL)
 def test_wrong_native_spectrum_independent_current_digest(self):
    g,*_=self.make();r=Reader(g);p=next(p for p in g.issued.pages if p.kind=='adic8');ks=(p.slots[0].key,);truth=r.read_batch(g.issued,ks);before=g.stats['direct_digest_verified']
    with patch('experiments.knowledge_core_unification.purple_native_adic_plan_jan01.kernel.decode_residue',return_value=np.zeros(p.width,dtype=np.int64)):out=r.read_batch(g.issued,ks)
    self.assertEqual(out,truth);self.assertEqual(g.stats['direct_digest_verified'],before);self.assertEqual(g.stats['direct_fallback'],1)
 def test_explicit_native_unavailable_exact_python_fallback(self):
    g,*_=self.make();r=Reader(g);p=next(p for p in g.issued.pages if p.kind=='adic8');ks=(p.slots[0].key,);truth=r.read_batch(g.issued,ks)
    with patch.dict(os.environ,{kernel.LIB_ENV:''}):out=r.read_batch(g.issued,ks)
    self.assertEqual(out,truth);self.assertEqual(g.stats['native_candidate_fallback'],1);self.assertEqual(g.stats['direct_fallback'],0)
 def test_stale_epoch_and_source_write_parity(self):
    a,f,p,r0=self.make(seed=27519);b,*_=self.make(seed=27519);r=Reader(a);q=PriorReader(b);old=a.issued;n=len(a.owner._journal);ks=tuple(old.memory._index);ops=next(op for name,op in operations(f,p,r0)if name=='revision')
    self.assertEqual(r.read_batch(old,ks),q.read_batch(b.issued,ks));x=r.controlled(lambda:a.write(ops));y=q.controlled(lambda:b.write(ops));self.assertEqual(x.status,y.status);self.assertEqual(a.issued.memory.wire(),b.issued.memory.wire());self.assertEqual(a.owner.dumps(),b.owner.dumps());self.assertEqual(len(a.owner._journal)-n,len(ops));self.assertFalse(old.current());self.assertEqual(r.read_batch(old,(ks[0],)),(('stale_or_pending',None),));self.assertEqual(r.read_batch(a.issued,ks),q.read_batch(b.issued,ks))
 def test_current_pin_missing_and_uncontrolled_native_denied(self):
    g,*_=self.make();r=Reader(g);x=g.issued;p=x.pages[0];k=p.slots[0].key;old=g._page_pins.pop(id(p))
    try:self.assertEqual(r.read_batch(x,(k,)),(('stale_or_pending',None),))
    finally:g._page_pins[id(p)]=old
    with self.assertRaises(ValueError):native_read_batch(x,(k,))
 def test_actual_pending_cap_no_native_use(self):
    g,f,p,r0=self.make();cap=g.allocation()['combined'];a,*_=self.make(cap=cap);r=Reader(a);old=a.issued;ops=next(o for name,o in operations(f,p,r0)if name=='weak_witness');u=r.controlled(lambda:a.write(ops));self.assertEqual(u.status,'source_committed_memory_pending');n=a.stats.get('native_residue_calls',0);self.assertEqual(r.read_batch(old,(old.pages[0].slots[0].key,)),(('stale_or_pending',None),));self.assertEqual(a.stats.get('native_residue_calls',0),n)
if __name__=='__main__':unittest.main()
