import os,unittest
from collections import Counter
import numpy as np
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_shared_basis_jan01.codec import Policy,lattice_pack,capture as flat_capture
from ..purple_integer_residual_jan01.fast_capture import capture as geo_capture
from ..purple_integer_residual_jan01.decoder import Q
from ..purple_persistent_shared_jan01.body import Body
from ..purple_persistent_shared_jan01.checkpoint import export,restore,h
from ..purple_persistent_shared_jan01.certificate import validate_issue,audit
from ..purple_shared_basis_jan01.gate import source
from ..purple_stream_walsh_jan01.read import StaticReader
from ..purple_incremental_factor_jan01.world import schedule
from .capture import vector_pack,vector_assignment,ordinary_assignment,capture
from .write import Writer
TOTAL=448<<10
@unittest.skipUnless(all(os.environ.get(k)for k in('PURPLE_GRAM_LIB','PURPLE_PACKED_LIB','PURPLE_STREAM_WALSH_LIB')),'explicit trusted native candidates')
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.raw={}
  for carrier in ('flat','geo'):
   o,cls.f,cls.p,cls.r=make(26811,48,'correlated',24);a=Body.open(o,Policy(('sense',),26811,carrier,True,lattice_bits=40),4<<20,cache_budget=TOTAL if carrier=='geo'else 0,pair_budget=0,share_metadata=True);cls.raw[carrier]=export(a)
 def setUp(self):self.a=restore(self.raw['geo'],h(self.raw['geo']))
 def test_pack_byte_identical_all_widths_and_signs(self):
  rng=np.random.default_rng(42)
  for size in range(1,9):
   lim=min(2**(8*size-1)-1,2**61);v=np.array([0,1,-1,lim,-lim,*map(int,rng.integers(-min(lim,2**50),min(lim,2**50)+1,64,dtype=np.int64))],dtype=np.int64)
   for w in (1.,16.,np.sqrt(512)):
    sig=v.astype(float)/(Q*w);self.assertEqual(vector_pack(sig,w,40),lattice_pack(sig,w,40))
 def test_actual_assignment_identical_raw_and_prior_numeric(self):
  for carrier in ('geo','flat'):
   a=restore(self.raw[carrier],h(self.raw[carrier]));g=a.gate;x=g.issued
   for p in x.pages:
    for fields in ({s.key:source(a.owner,s.key,s)for s in p.slots},p.decode(g.policy,x.memory.templates,g.cache)):
     v=vector_assignment(p.slots,fields,g.policy,x.memory.templates,Counter());b=ordinary_assignment(p.slots,fields,g.policy,x.memory.templates);self.assertEqual(v[:3],b[:3]);self.assertTrue(np.array_equal(v[3],b[3]));self.assertEqual(v[4],b[4])
 def test_actual_capture_pages_equal_both_carriers(self):
  for carrier in ('geo','flat'):
   a=restore(self.raw[carrier],h(self.raw[carrier]));g=a.gate;x=g.issued;fn=geo_capture if carrier=='geo'else flat_capture
   for p in x.pages:
    fields={s.key:source(a.owner,s.key,s)for s in p.slots};b=fn(p.slots,fields,g.policy,x.memory.templates,g.cache);v=capture(p.slots,fields,g.policy,x.memory.templates,g.cache,Counter(),'vector');self.assertEqual(v,b)
 def test_actual_sorted_flat_control_equal(self):
  a=restore(self.raw['flat'],h(self.raw['flat']));g=a.gate;x=g.issued
  for p in x.pages:
   fields={s.key:source(a.owner,s.key,s)for s in p.slots};b=flat_capture(p.slots,fields,g.policy,x.memory.templates,g.cache);self.assertEqual(capture(p.slots,fields,g.policy,x.memory.templates,g.cache,Counter(),'sorted'),b)
 def parity(self,a,b):
  x=a.gate.issued;y=b.gate.issued;self.assertEqual(a.owner.dumps(),b.owner.dumps());self.assertEqual(x.epoch,y.epoch);self.assertEqual(x.source_seal,y.source_seal);self.assertEqual(x.generation,y.generation);self.assertEqual(x.memory.wire(),y.memory.wire());self.assertTrue(x.current()and y.current());validate_issue(x);validate_issue(y)
 def actual(self,carrier):
  a=restore(self.raw[carrier],h(self.raw[carrier]));b=restore(self.raw[carrier],h(self.raw[carrier]));r0=StaticReader(a.gate,32)if carrier=='geo'else None;r1=StaticReader(b.gate,32)if carrier=='geo'else None;w=Writer(b);ops=[(n,o)for n,k,o in schedule(self.f,self.p,self.r)][:4]
  for name,op in ops:
   px=a.gate.issued;py=b.gate.issued;old={id(p):p.seal for p in py.pages};n=len(b.owner._journal);x=r0.controlled(lambda:a.write(op))if r0 else a.write(op);y=r1.controlled(lambda:w.write(op))if r1 else w.write(op);self.assertEqual(x.status,'source_and_memory_current');self.assertEqual(y.status,x.status);self.assertEqual(len(b.owner._journal)-n,len(op));self.parity(a,b);self.assertFalse(px.current()or py.current());self.assertTrue(all(p.seal==old[id(p)]for p in b.gate.issued.pages if id(p)in old))
  self.assertEqual(w.stats['commit_calls'],len(ops));self.assertEqual(w.stats.get('candidate_fallback',0),0)
  if r1:self.assertLessEqual(r1.pool.accounting()['actual_aux_heap'],TOTAL)
 def test_actual_geo_writer_byte_parity(self):self.actual('geo')
 def test_actual_flat_writer_byte_parity(self):self.actual('flat')
 def test_single_commit_pending_reissue_no_replay(self):
  a=Body.open(type(self.a.owner).loads(self.a.owner.dumps()),self.a.gate.policy,self.a.gate.allocation()['combined'],cache_budget=TOTAL,pair_budget=0,share_metadata=True);r=StaticReader(a.gate,32);w=Writer(a);old=a.gate.issued;ops=next(o for n,o in operations(self.f,self.p,self.r)if n=='weak_witness');n=len(a.owner._journal);x=r.controlled(lambda:w.write(ops));self.assertEqual(x.status,'source_committed_memory_pending');self.assertEqual(len(a.owner._journal)-n,len(ops));self.assertFalse(old.current());y=r.controlled(w.resume);self.assertEqual(y.status,x.status);self.assertEqual(len(a.owner._journal)-n,len(ops));self.assertEqual(w.stats['commit_calls'],1)
 def test_invalid_source_CAS_rolls_back(self):
  from dataclasses import replace
  a=self.a;w=Writer(a);r=StaticReader(a.gate,64);old=a.owner.dumps();g=a.gate.issued.generation;ops=next(o for n,o in operations(self.f,self.p,self.r)if n=='revision');bad=(replace(ops[0],expected_prior=9001),*ops[1:])
  with self.assertRaises(ValueError):r.controlled(lambda:w.write(bad))
  self.assertEqual(a.owner.dumps(),old);self.assertEqual(a.gate.issued.generation,g);self.assertTrue(a.gate.issued.current());self.assertEqual(w.stats.get('commit_calls',0),0)
 def test_candidate_fallback_no_source_replay(self):
  from unittest.mock import patch
  a=self.a;w=Writer(a);r=StaticReader(a.gate,32);ops=next(o for n,o in operations(self.f,self.p,self.r)if n=='revision');n=len(a.owner._journal)
  with patch('experiments.knowledge_core_unification.purple_vector_capture_jan01.write.revise',side_effect=ValueError('candidate unsupported')):v=r.controlled(lambda:w.write(ops))
  self.assertEqual(v.status,'source_and_memory_current');self.assertEqual(len(a.owner._journal)-n,len(ops));self.assertEqual(w.stats['candidate_fallback'],1);self.assertEqual(w.stats['commit_calls'],1)
if __name__=='__main__':unittest.main()
