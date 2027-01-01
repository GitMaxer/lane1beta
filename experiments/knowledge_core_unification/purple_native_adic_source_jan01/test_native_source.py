import os,unittest,ctypes
from dataclasses import replace
from unittest.mock import patch
from collections import Counter
import numpy as np
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_shared_basis_jan01.codec import Policy,LATTICE
from ..purple_integer_residual_jan01.decoder import Q
from ..purple_cached_adic_transport_jan01.gate import TransportGate as PriorGate
from ..purple_cached_adic_transport_jan01 import basis
from ..purple_adic_bitplanes_jan01 import adic
from ..purple_native_adic_compile_jan01 import compiler
from ..purple_native_adic_plan_jan01 import kernel as decoder
from ..purple_native_adic_compile_jan01.read import Reader as PriorReader
from ..purple_transport_memory_jan01.test_transport import raw_count,original_wire
from ..purple_vector_lattice_jan01.decode import words
from . import encoder,restore
from .gate import TransportGate
from .memory import TransportMemory
from .read import Reader,TOTAL
@unittest.skipUnless(all(os.environ.get(k)for k in('PURPLE_GRAM_LIB','PURPLE_PACKED_LIB','PURPLE_STREAM_WALSH_LIB','PURPLE_ADIC_PLAN_LIB','PURPLE_ADIC_COMPILE_LIB','PURPLE_ADIC_ENCODE_LIB')),'explicit trusted native candidates')
class Tests(unittest.TestCase):
 def make(self,seed=27711,n=48,regime='repeated',c=24,cap=4<<20,mode='native',cached=True):
    o,f,p,r=make(seed,n,regime,c);pol=Policy(('sense',),seed,'geo',True,lattice_bits=40);g=TransportGate(o,pol,cap,'adic',cache_budget=TOTAL-(192<<10)if cached else TOTAL,pair_budget=0,read_mode='cached'if cached else'bitset',basis_budget=192<<10 if cached else 0,basis_storage='zlib',restore_mode=mode);return g,f,p,r
 def test_native_descriptor_packet_and_original_actual_random(self):
    rng=np.random.default_rng(42);seen=set()
    for seed,n,regime,c in ((27711,48,'repeated',24),(27713,128,'unstructured',64)):
        g,*_=self.make(seed,n,regime,c,cached=False)
        for p in g.issued.pages:
            if p.kind!='adic8':continue
            l=p.envelope().layout(g.policy);seen.add(l.width);orig=p.restore(g.policy,g.issued.memory.templates);y=words(orig.payload,p.width);self.assertEqual(encoder.encode_fixed(l,y),basis.encode_fixed(l,y));self.assertEqual(restore.candidate(p.envelope(),p.packet,g.policy,g.issued.memory.templates),orig)
            for x in (np.zeros(l.r,dtype=np.int64),np.full(l.r,Q,dtype=np.int64),np.full(l.r,-Q,dtype=np.int64),rng.integers(-Q,Q+1,l.r,dtype=np.int64)):
                yy=l.forward_int(x);self.assertEqual(encoder.descriptor(l,yy),adic.image_encode(l,yy,8)[8])
    self.assertEqual(seen,{256,512})
 def test_outside_image_and_malformed_c_shape(self):
    g,*_=self.make();p=next(p for p in g.issued.pages if p.kind=='adic8');l=p.envelope().layout(g.policy);y=np.zeros(l.width,dtype=np.int64);y[0]=4
    with self.assertRaises(ValueError):encoder.descriptor(l,y)
    y[0]=1
    with self.assertRaises(ValueError):encoder.descriptor(l,y)
    z=adic.generators(l,8);nb=l.width//8;n,w,_=compiler.sizes(l.width,l.r);raw=b''.join(v.to_bytes(nb,'little')for col in z for v in col);y=l.forward_int(np.arange(l.r,dtype=np.int64));target=b''.join(v.to_bytes(nb,'little')for v in adic.planes(y//2,8));out=np.full(l.r,173,np.uint8);work=np.empty(w,np.uint64);r=(ctypes.c_uint16*8)();written=ctypes.c_size_t(0);_,f,_=encoder._load(os.environ[encoder.LIB_ENV]);a=ctypes.c_char_p(raw);b=ctypes.c_char_p(target);o=ctypes.c_void_p(out.ctypes.data);q=ctypes.c_void_p(work.ctypes.data);p0=ctypes.byref(written)
    for args in ((a,n-1,b,len(target),o,l.r,r,8,q,w,p0,l.width,8,l.r),(a,n,b,len(target)-1,o,l.r,r,8,q,w,p0,l.width,8,l.r),(a,n,b,len(target),o,l.r-1,r,8,q,w,p0,l.width,8,l.r),(a,n,b,len(target),o,l.r,r,7,q,w,p0,l.width,8,l.r),(a,n,b,len(target),o,l.r,r,8,q,w-1,p0,l.width,8,l.r)):
        self.assertNotEqual(f(*args),0);self.assertTrue(np.all(out==173));self.assertEqual(written.value,0)
    self.assertEqual(f(a,n,b,len(target),o,l.r,r,8,q,w,p0,l.width,8,l.r),0);self.assertEqual((out[:written.value].tobytes(),tuple(r)),adic.image_encode(l,y,8)[8])
 def test_actual_prior_encoder_only_and_both_same_wire_current(self):
    aa=[self.make(seed=27715,n=96,regime='correlated',c=48,mode=m)[0]for m in ('python','native')];o,*_=make(27715,96,'correlated',48);prior=PriorGate(o,aa[0].policy,4<<20,'adic',cache_budget=TOTAL-(192<<10),read_mode='cached',basis_budget=192<<10,basis_storage='zlib');aa.append(prior);rr=[Reader(aa[0]),Reader(aa[1]),PriorReader(aa[2])];ks=tuple(aa[0].issued.memory._index)
    out=[r.read_batch(g.issued,ks)for r,g in zip(rr,aa)];self.assertEqual(out[0],out[1]);self.assertEqual(out[0],out[2]);self.assertTrue(all(s=='recovered'for s,_ in out[0]));self.assertTrue(all(g.issued.memory.wire()==prior.issued.memory.wire()and g.owner.dumps()==prior.owner.dumps()and original_wire(g.issued)==original_wire(prior.issued)and raw_count(g)==0 for g in aa));self.assertGreater(aa[0].stats['native_encoder_calls'],0);self.assertGreater(aa[1].stats['source_native_restore_exact'],0)
 def test_faulty_native_restore_independent_original_seal(self):
    g,*_=self.make(cached=False);p=next(p for p in g.issued.pages if p.kind=='adic8');truth=p.restore(g.policy,g.issued.memory.templates);stats=Counter()
    with patch('experiments.knowledge_core_unification.purple_native_adic_plan_jan01.kernel.decode_residue',return_value=np.zeros(p.width,dtype=np.int64)):out=p.restore(g.policy,g.issued.memory.templates,'native',stats)
    self.assertEqual(out,truth);self.assertEqual(stats['source_native_restore_fallback'],1);self.assertEqual(stats['source_native_restore_exact'],0)
 def test_faulty_encoder_strict_python_original_fallback(self):
    g,*_=self.make(cached=False);truth=g.issued.memory.wire()
    def bad(l,y,stats):return basis.encode_fixed(l,np.zeros(l.width,dtype=np.int64))
    with patch('experiments.knowledge_core_unification.purple_native_adic_source_jan01.encoder.encode_fixed',side_effect=bad):a,*_=self.make(cached=False)
    self.assertEqual(a.issued.memory.wire(),truth);self.assertGreater(a.stats['native_encoder_original_refused'],0);self.assertEqual(original_wire(a.issued),original_wire(g.issued))
 def test_unavailable_native_encoder_restore_python_exact(self):
    a,*_=self.make(cached=False)
    with patch.dict(os.environ,{encoder.LIB_ENV:'',compiler.LIB_ENV:''}):b,*_=self.make(cached=False)
    self.assertEqual(a.issued.memory.wire(),b.issued.memory.wire());self.assertGreater(b.stats['native_encoder_fallback'],0);self.assertGreater(b.stats['source_native_restore_fallback'],0);self.assertEqual(original_wire(a.issued),original_wire(b.issued))
 def test_cross_compatible_wire_independent_source_restore(self):
    a,*_=self.make(cached=False);o=type(a.owner).loads(a.owner.dumps());q=PriorGate.restore_wire(o,a.issued.memory.wire(),a.combined_budget,'adic',cache_budget=TOTAL,pair_budget=0,read_mode='bitset');self.assertEqual(a.issued.memory.wire(),q.issued.memory.wire());o=type(q.owner).loads(q.owner.dumps());b=TransportGate.restore_wire(o,q.issued.memory.wire(),q.combined_budget,'adic',cache_budget=TOTAL,pair_budget=0,read_mode='bitset',restore_mode='native');self.assertEqual(b.issued.memory.wire(),q.issued.memory.wire());self.assertGreater(b.stats['source_native_restore_exact'],0);self.assertEqual(original_wire(b.issued),original_wire(q.issued));self.assertEqual(raw_count(b),0)
 def test_actual_source_revision_and_immutable_mode(self):
    a,f,p,r0=self.make(seed=27719);b,*_=self.make(seed=27719,mode='python');r=Reader(a);q=Reader(b);old=a.issued;n=len(a.owner._journal);ks=tuple(old.memory._index);pins={id(p):p.auth_pin for p in old.pages};ops=next(op for name,op in operations(f,p,r0)if name=='revision')
    self.assertEqual(r.read_batch(old,ks),q.read_batch(b.issued,ks));x=r.controlled(lambda:a.write(ops));y=q.controlled(lambda:b.write(ops));self.assertEqual(x.status,y.status);self.assertEqual(a.issued.memory.wire(),b.issued.memory.wire());self.assertEqual(a.owner.dumps(),b.owner.dumps());self.assertEqual(len(a.owner._journal)-n,len(ops));self.assertFalse(old.current());self.assertEqual(r.read_batch(old,(ks[0],)),(('stale_or_pending',None),));self.assertTrue(all(p.auth_pin==pins[id(p)]for p in a.issued.pages if id(p)in pins));self.assertEqual(r.read_batch(a.issued,ks),q.read_batch(b.issued,ks));a.restore_mode='python';self.assertFalse(a.issued.current())
 def test_new_page_proof_forgery_refused_at_source_issue(self):
    g,f,p,r=self.make(cached=False);old=g.issued;n=len(g.owner._journal);ops=next(op for name,op in operations(f,p,r)if name=='revision');d=g.commit(g.prepare(old,ops));g.consume();m,s=g.build_candidate(d);oldids={id(p)for p in old.pages};badp=next(p for p in m.pages if id(p)not in oldids and p.kind!='original');bad=replace(badp,proof_pin='0'*64);bm=TransportMemory.assemble(m.owner,m.policy,m.epoch,m.templates,tuple(bad if p0 is badp else p0 for p0 in m.pages));self.assertTrue(bm.content_current())
    with self.assertRaises(ValueError):g.issue((bm,s),d)
    self.assertIs(g.pending,d);self.assertFalse(old.current());u=g.resume();self.assertEqual(u.status,'source_and_memory_current');self.assertEqual(len(g.owner._journal)-n,len(ops))
 def test_source_pending_no_replay_no_native_stale(self):
    g,f,p,r0=self.make();cap=g.allocation()['combined'];a,*_=self.make(cap=cap);r=Reader(a);old=a.issued;n=len(a.owner._journal);ops=next(o for name,o in operations(f,p,r0)if name=='weak_witness');u=r.controlled(lambda:a.write(ops));self.assertEqual(u.status,'source_committed_memory_pending');n0=a.stats.get('native_residue_calls',0);self.assertEqual(r.read_batch(old,(old.pages[0].slots[0].key,)),(('stale_or_pending',None),));self.assertEqual(a.stats.get('native_residue_calls',0),n0);v=r.controlled(a.resume);self.assertEqual(v.status,u.status);self.assertEqual(len(a.owner._journal)-n,len(ops));self.assertEqual(a.combined_budget,cap)
 def test_source_only_epoch_retires_old_same_generation(self):
    a,f,p,r0=self.make();r=Reader(a);old=a.issued;ops=next(o for n,o in operations(f,p,r0)if n=='weak_witness');u=r.controlled(lambda:a.write(ops));self.assertEqual(u.status,'source_and_memory_current');self.assertEqual(a.issued.generation,old.generation);self.assertNotEqual(a.issued.transport_root,old.transport_root);self.assertFalse(old.current())
if __name__=='__main__':unittest.main()
