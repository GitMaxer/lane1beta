import os,unittest
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_shared_basis_jan01.codec import Policy,LATTICE
from ..purple_direct_transport_jan01.gate import TransportGate as V2Gate
from ..purple_transport_memory_jan01.test_transport import raw_count,original_wire
from ..purple_vector_lattice_jan01.decode import words
from ..purple_adic_bitplanes_jan01 import adic
from . import basis
from .gate import TransportGate
from .memory import TransportMemory
from .read import Reader,TOTAL,WORK
@unittest.skipUnless(all(os.environ.get(k)for k in('PURPLE_GRAM_LIB','PURPLE_PACKED_LIB','PURPLE_STREAM_WALSH_LIB')),'explicit trusted native candidates')
class Tests(unittest.TestCase):
 def make(self,seed=27411,mode='cached',n=48,regime='repeated',c=24,cap=4<<20,reserve=128<<10,storage='zlib'):
    o,f,p,r=make(seed,n,regime,c);pol=Policy(('sense',),seed,'geo',True,lattice_bits=40);reserve=reserve if mode=='cached'else 0;g=TransportGate(o,pol,cap,'adic',cache_budget=TOTAL-reserve,pair_budget=0,read_mode=mode,basis_budget=reserve,basis_storage=storage);return g,f,p,r
 def test_independent_packed_compressed_plan(self):
    g,*_=self.make();x=g.issued
    for p in x.pages:
        if p.kind!='adic8':continue
        l=p.envelope().layout(g.policy);z=basis.compile(l,8);q=basis.CompressedPlan.from_plan(z);self.assertEqual(q.unpack(l,8),z);y=adic.decode(l,p.packet);n=int.from_bytes(p.packet[4:6],'little');v=basis.decode_residue(z,l,p.packet[6:6+n]);self.assertTrue(np.array_equal(v,(y//2)%256))
 def test_actual_cache_admission_and_no_raw(self):
    for storage in ('packed','zlib'):
        g,*_=self.make(storage=storage);r=Reader(g);x=g.issued;p=next(p for p in x.pages if p.kind=='adic8');ks=tuple(s.key for s in p.slots)
        ref=g.stats['restore_calls'];out=[r.read_batch(x,ks)for _ in range(4)];self.assertTrue(all(v==out[0]for v in out));self.assertTrue(all(s=='recovered'for s,_ in out[0]));self.assertEqual(g.stats['restore_calls'],ref);self.assertEqual(g.stats['direct_digest_verified'],4);self.assertEqual(g.basis.stats['hits'],2);self.assertLessEqual(r.accounting()['combined_aux_charged'],TOTAL);self.assertEqual(raw_count(g),0)
 def test_v2_w3_actual_exact_source_wire(self):
    g,*_=self.make(seed=27413,mode='bitset',n=96,regime='correlated',c=48);o,*_=make(27413,96,'correlated',48);v=V2Gate(o,g.policy,4<<20,'geo',cache_budget=TOTAL,pair_budget=0,read_mode='bitset');self.assertEqual(g.owner.dumps(),v.owner.dumps());self.assertEqual(original_wire(g.issued),original_wire(v.issued));self.assertLess(len(g.issued.memory.wire()),len(v.issued.memory.wire()));ks=tuple(g.issued.memory._index);self.assertEqual(g.issued.read_batch(ks),v.issued.read_batch(ks))
 def test_wire_restore_independent_and_no_precompiled_basis(self):
    g,*_=self.make();r=Reader(g);x=g.issued;p=next(p for p in x.pages if p.kind=='adic8');ks=(p.slots[0].key,)
    for _ in range(3):self.assertEqual(r.read_batch(x,ks)[0][0],'recovered')
    o=type(g.owner).loads(g.owner.dumps());q=TransportGate.restore_wire(o,x.memory.wire(),g.combined_budget,'adic',cache_budget=TOTAL-(128<<10),read_mode='cached',basis_budget=128<<10,basis_storage='zlib');self.assertFalse(q.basis.entries);self.assertEqual(q.issued.memory.wire(),x.memory.wire());self.assertEqual(original_wire(q.issued),original_wire(x));self.assertEqual(q.issued.transport_root,x.transport_root);self.assertEqual(raw_count(q),0)
 def test_false_cached_residue_current_digest_requires_original_fallback(self):
    g,*_=self.make();r=Reader(g);x=g.issued;p=next(p for p in x.pages if p.kind=='adic8');ks=(p.slots[0].key,);truth=r.read_batch(x,ks);before=g.stats['direct_digest_verified']
    with patch('experiments.knowledge_core_unification.purple_cached_adic_transport_jan01.basis.decode_residue',return_value=np.zeros(p.width,dtype=np.int64)):
        # Strict original independent W47 parser still valid; no wrong value.
        out=r.read_batch(x,ks)
    self.assertEqual(out,truth);self.assertEqual(g.stats['direct_digest_verified'],before);self.assertEqual(g.stats['direct_fallback'],1)
 def test_forged_cache_payload_cannot_admit_wrong_current_spectrum(self):
    g,*_=self.make(storage='packed');r=Reader(g);x=g.issued;p=next(p for p in x.pages if p.kind=='adic8');ks=(p.slots[0].key,)
    for _ in range(3):truth=r.read_batch(x,ks)
    l=p.envelope().layout(g.policy);z=g.basis.entries[l.pin()];raw=bytes(len(z.raw));fake=replace(z,raw=raw,pin=basis.plan_pin(z.layout_pin,z.w,z.k,z.ranks,raw));self.assertTrue(fake.intact(l,8))
    # Even attacker recomputes geometry-only plan digest; actual y commitment
    # and independent original reconstruction still prevent wrong knowledge.
    g.basis.entries[l.pin()]=fake
    out=r.read_batch(x,ks);self.assertEqual(out,truth);self.assertGreater(g.stats['direct_fallback'],0)
 def test_ledger_tamper_and_uncontrolled_source_read_refuse(self):
    g,*_=self.make();r=Reader(g);x=g.issued;p=next(p for p in x.pages if p.kind=='adic8');ks=(p.slots[0].key,)
    for _ in range(3):self.assertEqual(r.read_batch(x,ks)[0][0],'recovered')
    g.basis.payload=0;out=r.read_batch(x,ks);self.assertEqual(out,(('interference',None),));self.assertTrue(g.basis.retired)
    q,*_=self.make();qq=Reader(q);xx=q.issued;pp=next(p for p in xx.pages if p.kind=='adic8');self.assertNotEqual(xx.read_batch((pp.slots[0].key,))[0][0],'recovered')
 def test_actual_source_change_and_stale_issue(self):
    g,f,p,r0=self.make(seed=27419);r=Reader(g);old=g.issued;ks=tuple(old.memory._index);ref=r.read_batch(old,ks);pins={id(p):p.auth_pin for p in old.pages};n=len(g.owner._journal);ops=next(op for name,op in operations(f,p,r0)if name=='revision');x=r.controlled(lambda:g.write(ops));self.assertEqual(x.status,'source_and_memory_current');self.assertEqual(len(g.owner._journal)-n,len(ops));self.assertFalse(old.current());self.assertEqual(r.read_batch(old,(ks[0],)),(('stale_or_pending',None),));self.assertTrue(all(p.auth_pin==pins[id(p)]for p in g.issued.pages if id(p)in pins));self.assertEqual(raw_count(g),0)
 def test_source_only_epoch_retires_old_digest(self):
    g,f,p,r0=self.make();r=Reader(g);old=g.issued;ops=next(o for n,o in operations(f,p,r0)if n=='weak_witness');u=r.controlled(lambda:g.write(ops));self.assertEqual(u.status,'source_and_memory_current');self.assertEqual(g.issued.generation,old.generation);self.assertNotEqual(g.issued.transport_root,old.transport_root);self.assertFalse(old.current())
 def test_pending_budget_denies_old_and_no_source_replay(self):
    g,f,p,z=self.make();cap=g.allocation()['combined'];a,_,_,_=self.make(cap=cap);r=Reader(a);old=a.issued;n=len(a.owner._journal);ops=next(o for n,o in operations(f,p,z)if n=='weak_witness');u=r.controlled(lambda:a.write(ops));self.assertEqual(u.status,'source_committed_memory_pending');self.assertEqual(r.read_batch(old,(old.pages[0].slots[0].key,)),(('stale_or_pending',None),));self.assertEqual(len(a.owner._journal)-n,len(ops));v=r.controlled(a.resume);self.assertEqual(v.status,u.status);self.assertEqual(len(a.owner._journal)-n,len(ops));self.assertEqual(a.combined_budget,cap)
 def test_forged_source_competitor_omission_invalid(self):
    g,f,p,r=self.make(mode='bitset');old=g.issued;ops=next(o for n,o in operations(f,p,r)if n=='revision');d=g.commit(g.prepare(old,ops));g.consume();m,s=g.build_candidate(d)
    # Omit an unrelated full page; complete inventory must reject even if
    # resulting dictionary anchors remain valid (otherwise assembly rejects).
    try:bad=TransportMemory.assemble(m.owner,m.policy,m.epoch,m.templates,m.pages[:-1])
    except ValueError:return
    with self.assertRaises(ValueError):g.issue((bad,s),d)
    self.assertIs(g.pending,d);self.assertFalse(old.current())
 def test_compressed_plan_malformed_refuses(self):
    g,*_=self.make();p=next(p for p in g.issued.pages if p.kind=='adic8');l=p.envelope().layout(g.policy);z=basis.CompressedPlan.from_plan(basis.compile(l,8))
    for q in (replace(z,data=z.data[:-1]),replace(z,raw_length=z.raw_length+1),replace(z,ranks=(1,)*100),replace(z,raw_pin=b''),replace(z,pin=b'')):
        with self.assertRaises((ValueError,TypeError)):q.unpack(l,8)
 def test_new_page_proof_forgery_refused_at_source_issue(self):
    g,f,p,r=self.make(mode='bitset');old=g.issued;n=len(g.owner._journal);ops=next(op for name,op in operations(f,p,r)if name=='revision');d=g.commit(g.prepare(old,ops));g.consume();m,s=g.build_candidate(d);oldids={id(p)for p in old.pages};badp=next(p for p in m.pages if id(p)not in oldids and p.kind!='original');bad=replace(badp,proof_pin='0'*64);bm=TransportMemory.assemble(m.owner,m.policy,m.epoch,m.templates,tuple(bad if p0 is badp else p0 for p0 in m.pages));self.assertTrue(bm.content_current())
    with self.assertRaises(ValueError):g.issue((bm,s),d)
    self.assertIs(g.pending,d);self.assertFalse(old.current());u=g.resume();self.assertEqual(u.status,'source_and_memory_current');self.assertEqual(len(g.owner._journal)-n,len(ops))
 def test_futile_oversize_plan_honest_uncached(self):
    g,*_=self.make(seed=27417,n=128,regime='unstructured',c=64,reserve=32<<10,storage='packed');r=Reader(g);p=max((p for p in g.issued.pages if p.kind=='adic8'),key=lambda p:p.width);ks=(p.slots[0].key,)
    for _ in range(3):self.assertEqual(r.read_batch(g.issued,ks)[0][0],'recovered')
    self.assertFalse(g.basis.retired);self.assertGreater(g.basis.stats['uncached_budget'],0);self.assertFalse(g.basis.entries);self.assertLessEqual(r.accounting()['combined_aux_charged'],TOTAL)
if __name__=='__main__':unittest.main()
