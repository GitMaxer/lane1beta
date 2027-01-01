import os,unittest
from dataclasses import replace
from unittest.mock import patch
from collections import Counter
import numpy as np
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_shared_basis_jan01.codec import Policy,LATTICE
from ..purple_transport_memory_jan01.gate import TransportGate as V1Gate
from ..purple_transport_memory_jan01.test_transport import raw_count,original_wire
from ..purple_geometric_bitplanes_jan01 import parity
from ..purple_integer_residual_jan01.decoder import Q
from ..purple_vector_lattice_jan01.decode import words
from .gate import TransportGate,inventory
from .read import Reader,TOTAL
from .bitset import evaluate,decode_outer
@unittest.skipUnless(all(os.environ.get(k)for k in('PURPLE_GRAM_LIB','PURPLE_PACKED_LIB','PURPLE_STREAM_WALSH_LIB')),'explicit trusted native candidates')
class Tests(unittest.TestCase):
 def make(self,seed=27211,carrier='geo',mode='bitset',n=48,regime='repeated',c=24,cap=4<<20):
  o,f,p,r=make(seed,n,regime,c);pol=Policy(('sense',),seed,carrier,True,lattice_bits=40);g=TransportGate(o,pol,cap,'geo'if carrier=='geo'else'generic',cache_budget=TOTAL if carrier=='geo'else 0,pair_budget=0,read_mode=mode);return g,f,p,r
 def test_bitset_independent_dense_evaluator(self):
  g,*_=self.make();rng=np.random.default_rng(42)
  for p in g.issued.pages:
   if p.kind!='outer3':continue
   l=p.envelope().layout(g.policy);k=parity.basis(l).shape[1]
   for _ in range(10):
    bits=rng.integers(0,2,k,dtype=np.uint8);co=sum(int(v)<<j for j,v in enumerate(bits));self.assertTrue(np.array_equal(evaluate(l,co),parity.evaluate(l,co)))
   self.assertTrue(np.array_equal(decode_outer(l,p.packet),parity.decode_outer(l,p.packet)))
 def test_actual_direct_digest_and_no_restore(self):
  g,*_=self.make();x=g.issued;p=next(p for p in x.pages if p.kind=='outer3');ks=tuple(s.key for s in p.slots);r=Reader(g,32);before=g.stats['restore_calls'];out=r.read_batch(x,ks);self.assertTrue(all(s=='recovered'for s,_ in out));self.assertEqual(g.stats['restore_calls'],before);self.assertEqual(g.stats['direct_digest_verified'],1);self.assertEqual(g.stats['direct_exact_pages'],1);self.assertEqual(raw_count(g),0)
 def test_actual_strict_dense_bitset_same_wire_fields(self):
  for carrier in ('flat','geo'):
   aa=[]
   for mode in ('strict','dense','bitset'):
    g,*_=self.make(seed=27213,carrier=carrier,mode=mode,n=96,regime='correlated',c=48);aa.append(g)
   self.assertTrue(all(g.issued.memory.wire()==aa[0].issued.memory.wire()and g.owner.dumps()==aa[0].owner.dumps()for g in aa))
   ks=tuple(aa[0].issued.memory._index);out=[g.issued.read_batch(ks)for g in aa];self.assertEqual(out[0],out[1]);self.assertEqual(out[0],out[2]);self.assertTrue(all(s=='recovered'for s,_ in out[0]))
 def test_faulty_native_spectrum_digest_refuses_direct_then_strict(self):
  g,*_=self.make();x=g.issued;p=next(p for p in x.pages if p.kind=='outer3');r=Reader(g,32);ks=tuple(s.key for s in p.slots);expected=p.restore(g.policy,x.memory.templates)
  with patch('experiments.knowledge_core_unification.purple_direct_transport_jan01.bitset.decode_outer',return_value=np.zeros(p.width,dtype=np.int64)):out=r.read_batch(x,ks)
  self.assertTrue(all(s=='recovered'for s,_ in out));self.assertEqual(g.stats['direct_fallback'],1);self.assertEqual(g.stats.get('direct_digest_verified',0),0);self.assertEqual(g.stats['restore_refused'],0)
 def test_mutated_proof_pin_current_refused(self):
  g,*_=self.make();x=g.issued;p=next(p for p in x.pages if p.kind=='outer3');old=p.proof_pin
  try:object.__setattr__(p,'proof_pin','0'*64);self.assertFalse(x.current());self.assertEqual(x.read_batch((p.slots[0].key,)),(('stale_or_pending',None),))
  finally:object.__setattr__(p,'proof_pin',old)
 def test_mutated_packet_recomputed_packet_pin_root_still_refused(self):
  g,*_=self.make();x=g.issued;p=next(p for p in x.pages if p.kind=='outer3');old=p.packet;pin=p.pin
  try:
   object.__setattr__(p,'packet',old[:-1]+bytes([old[-1]^1]));object.__setattr__(p,'pin',p.seal_transport());self.assertFalse(x.current())
  finally:object.__setattr__(p,'packet',old);object.__setattr__(p,'pin',pin)
 def test_wire_restore_derives_commitment_exact_original(self):
  g,*_=self.make();o=type(g.owner).loads(g.owner.dumps());r=TransportGate.restore_wire(o,g.issued.memory.wire(),g.combined_budget,g.method,cache_budget=TOTAL,pair_budget=0,read_mode='dense');self.assertEqual(r.issued.memory.wire(),g.issued.memory.wire());self.assertEqual(r.issued.transport_root,g.issued.transport_root);self.assertEqual(original_wire(r.issued),original_wire(g.issued));self.assertEqual(raw_count(r),0)
 def test_no_extra_wire_bytes_vs_v1(self):
  g,*_=self.make(seed=27217,n=96,regime='correlated',c=48);o,*_=make(27217,96,'correlated',48);v=V1Gate(o,g.policy,4<<20,'geo',cache_budget=TOTAL,pair_budget=0);self.assertEqual(len(g.issued.memory.wire()),len(v.issued.memory.wire()));self.assertEqual(original_wire(g.issued),original_wire(v.issued));self.assertEqual(g.allocation()['combined'],v.allocation()['combined'])
 def test_actual_source_change_exact_v1_and_old_pins(self):
  g,f,p,r=self.make(seed=27219);o,*_=make(27219,48,'repeated',24);v=V1Gate(o,g.policy,4<<20,'geo',cache_budget=TOTAL,pair_budget=0);rd=Reader(g,32);old=g.issued;pins={id(p):p.auth_pin for p in old.pages};ops=next(op for n,op in operations(f,p,r)if n=='revision');x=rd.controlled(lambda:g.write(ops));y=v.write(ops);self.assertEqual(x.status,y.status);self.assertEqual(x.status,'source_and_memory_current');self.assertEqual(g.owner.dumps(),v.owner.dumps());self.assertEqual(original_wire(g.issued),original_wire(v.issued));self.assertFalse(old.current());self.assertTrue(all(p.auth_pin==pins[id(p)]for p in g.issued.pages if id(p)in pins));self.assertEqual(raw_count(g),0)
 def test_current_pin_missing_refuses(self):
  g,*_=self.make();x=g.issued;p=x.pages[0];pin=g._page_pins.pop(id(p))
  try:self.assertFalse(x.current());self.assertEqual(x.read_batch((p.slots[0].key,)),(('stale_or_pending',None),))
  finally:g._page_pins[id(p)]=pin
 def test_actual_pending_cap_no_direct_stale(self):
  g,f,p,r=self.make();cap=g.allocation()['combined'];a,_,_,_=self.make(cap=cap);rd=Reader(a,32);old=a.issued;ops=next(o for n,o in operations(f,p,r)if n=='weak_witness');x=rd.controlled(lambda:a.write(ops));self.assertEqual(x.status,'source_committed_memory_pending');n=a.stats.get('direct_digest_verified',0);self.assertEqual(rd.read_batch(old,(old.pages[0].slots[0].key,)),(('stale_or_pending',None),));self.assertEqual(a.stats.get('direct_digest_verified',0),n)
 def test_forged_new_spectrum_commitment_rejected_before_issue(self):
  from .memory import TransportMemory
  g,f,p,r=self.make(seed=27221);old=g.issued;n=len(g.owner._journal);ops=next(op for name,op in operations(f,p,r)if name=='revision');d=g.commit(g.prepare(old,ops));g.consume();m,stats=g.build_candidate(d);oldids={id(p)for p in old.pages};badp=next(p for p in m.pages if id(p)not in oldids and p.kind!='original');bad=replace(badp,proof_pin='0'*64);bm=TransportMemory.assemble(m.owner,m.policy,m.epoch,m.templates,tuple(bad if p0 is badp else p0 for p0 in m.pages));self.assertTrue(bm.content_current())
  with self.assertRaises(ValueError):g.issue((bm,stats),d)
  self.assertIs(g.pending,d);self.assertFalse(old.current());u=g.resume();self.assertEqual(u.status,'source_and_memory_current');self.assertEqual(len(g.owner._journal)-n,len(ops))
 def test_generic_decoder_fault_strict_cannot_admit_wrong_source(self):
  g,*_=self.make(seed=27223,carrier='flat',n=96,regime='correlated',c=48);x=g.issued;p=next(p for p in x.pages if p.kind=='generic');ks=tuple(s.key for s in p.slots)
  with patch('experiments.knowledge_core_unification.purple_geometric_bitplanes_jan01.bitpack.unpack',return_value=np.zeros(2*sum(p.metadata(g.policy)[2]),dtype=np.int64)):out=x.read_batch(ks)
  self.assertTrue(all(s=='interference'for s,_ in out));self.assertEqual(g.stats['direct_fallback'],1);self.assertEqual(g.stats.get('direct_digest_verified',0),0);self.assertGreater(g.stats['restore_refused'],0)
 def test_weak_source_epoch_retires_exact_same_generation(self):
  g,f,p,r=self.make();old=g.issued;ops=next(o for n,o in operations(f,p,r)if n=='weak_witness');u=g.write(ops);self.assertEqual(u.status,'source_and_memory_current');self.assertEqual(g.issued.generation,old.generation);self.assertNotEqual(g.issued.transport_root,old.transport_root);self.assertFalse(old.current());self.assertEqual(old.read_batch((old.pages[0].slots[0].key,)),(('stale_or_pending',None),))
if __name__=='__main__':unittest.main()
