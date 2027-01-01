import unittest,json
from unittest.mock import patch
from ..purple_hkb_cross_color_jan01 import bridge as v1
from . import bridge as v2
from ..purple_hkb_public_interface_jan01.test_interface import boot,key,add
from ..purple_hkb_public_interface_jan01.interface import Write,Revoke
from ..purple_compact_sole_jan01.gate import CompactGate
from ..purple_compact_sole_jan01.carrier import CodecPolicy,CompactM
from ..hkb.bound_world import world,HOME
from ..hkb.body import _receipt
from ..hkb.superposition import Memory,_probe
from ..hkb.joint import factual
from ..hkb.lattice import Field
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route

def compact(seed,rep='compact',budget=500000):
 w=world(seed,12,reserved=('duplicate',));p=CodecPolicy(('sense',),seed,representation=rep,locality='context' if rep=='compact' else 'direct',column_cache_budget=1<<20,decision_cache_budget=1<<19);return w,CompactGate(w.body,p,budget)
def sample(w):
 q=_probe(key('held-0')).wire();cue=factual(w.body,_probe(key('held-0'))).paired;return q,(Route(HOME,'sense','agent','patient',cue),)

class Tests(unittest.TestCase):
 def test_v1_byte_compatible_three_raw_codecs(self):
  for i,t in enumerate(('stock','hybrid','budget')):
   w,b=boot(t,20201+i*2);q,r=sample(w);a=v1.issue_read(b,q);z=v2.issue_read(b,q);self.assertEqual(a,z);self.assertEqual(v1.issue_proposal(b,r),v2.issue_proposal(b,r));self.assertEqual(v2.receive_read(v2.pack_snapshot(a),b,q),v1.receive_read(a,b,q))
 def test_actual_compact_and_flat_no_raw_carrier_constructed(self):
  for rep in ('compact','flat'):
   with patch.object(Memory,'acquire',side_effect=AssertionError('raw M construction')):
    w,b=compact(20211,rep);q,r=sample(w);self.assertIs(type(b.issued.memory),CompactM)
    a=v2.issue_read(b,q);self.assertEqual(v2.parse(a)['body'],v2.parse(b.read(q).wire()));v=v2.receive_read(v2.pack_snapshot(a),b,q);self.assertEqual(v.status,'verified_source_receipt');rel={row[0]:.4 for row in v2.parse(a)['lanes']['blue']['rows']}
    for width in (256,512):
     p=v2.blue_projection(v,rel,b,q,width=width);self.assertTrue(p['exact_basis']);self.assertFalse(p['source_authority']);self.assertLess(p['max_occupancy_error'],1e-6)
    a=v2.issue_proposal(b,r);self.assertEqual(v2.receive_proposal(v2.pack_snapshot(a),b,r).status,'verified_resonance_only');self.assertEqual(v2.parse(a)['body'],v2.parse(b.propose(r).wire()))
 def test_ambiguity_revision_and_revocation(self):
  for rep in ('compact','flat'):
   w,b=compact(20221,rep);q,r=sample(w);before=v2.issue_proposal(b,r);b.write(add(w));self.assertEqual(v2.receive_proposal(before,b,r).status,'stale_or_wrong_directory');p=v2.issue_proposal(b,r,top_k=1);x=v2.parse(p);self.assertEqual(x['body']['status'],'ambiguous');self.assertIsNone(x['lanes']['yellow']['global_candidate_hint']);self.assertEqual(v2.receive_proposal(p,b,r,top_k=1).status,'verified_proposal_refusal');b.write((Revoke(_receipt(w.body._active['dup.red'][0])),));self.assertEqual(v2.receive_proposal(p,b,r,top_k=1).status,'stale_or_wrong_directory');self.assertEqual(v2.receive_proposal(v2.issue_proposal(b,r),b,r).status,'verified_resonance_only')
 def test_pending_budget_has_factual_source_no_geometry_or_proposal(self):
  for rep in ('compact','flat'):
   w,b=compact(20231,rep);cap=b.allocation()['combined'];w,b=compact(20231,rep,cap);q,r=sample(w);old=v2.issue_read(b,q);change=b.write(add(w));self.assertEqual(change.status,'source_committed_memory_pending');nq=_probe(key('duplicate')).wire();x=v2.issue_read(b,nq);d=v2.parse(x);self.assertEqual(d['body']['factual']['status'],'observed');self.assertEqual(d['body']['geometry']['status'],'pending_memory');self.assertEqual(d['lanes']['blue']['rows'],[]);self.assertIsNone(d['binding']['memory_generation']);self.assertEqual(v2.receive_read(x,b,nq).status,'verified_source_receipt');self.assertEqual(v2.receive_read(old,b,q).status,'stale_or_wrong_directory');p=v2.issue_proposal(b,r);self.assertEqual(v2.receive_proposal(p,b,r).status,'verified_proposal_refusal');b.resume(budget=500000);self.assertEqual(v2.receive_read(x,b,nq).status,'stale_or_wrong_directory');self.assertEqual(v2.parse(v2.issue_read(b,nq))['body']['geometry']['status'],'recovered')
 def test_self_rehashed_receipt_and_source_epoch(self):
  w,b=compact(20241);q,r=sample(w);a=v2.issue_read(b,q);x=v2.parse(a);x['body']['factual']['pins'][0][3]='0'*64;x['binding']['frame_sha']=v2.sha(v2.encode(x['body']));forged=v2.encode(x);self.assertIsNone(v2.receive_read(v2.pack_snapshot(forged),b,q).canonical)
  old=b._state();b.write((add(w)[0],));self.assertEqual(old[1:],b._state()[1:]);self.assertEqual(v2.receive_read(a,b,q).status,'stale_or_wrong_directory')
 def test_cross_carrier_reject_and_fake_concrete_interface(self):
  w,b=compact(20243);x,raw=boot('stock',20243);q,r=sample(w);a=v2.issue_read(b,q);self.assertEqual(b._state()[0::2],raw._state()[0::2]);self.assertEqual(v2.receive_read(a,raw,q).status,'stale_or_wrong_directory')
  class Duck:
   def __getattr__(self,k):return getattr(b,k)
  with self.assertRaises(ValueError):v2.issue_read(Duck(),q)
  with self.assertRaises(ValueError):v2.receive_read(a,Duck(),q)
 def test_uncertain_wrong_route_and_top_k_budget(self):
  w,b=compact(20251);q,r=sample(w);x=v2.parse(q);x['uncertain']=True;u=v2.encode(x);a=v2.issue_read(b,u);self.assertEqual(v2.parse(a)['lanes']['blue']['rows'],[]);self.assertIsNotNone(v2.receive_read(a,b,u).canonical)
  empty=(Route(HOME,'sense','agent','patient',Field(())),);p=v2.issue_proposal(b,empty);self.assertEqual(v2.parse(p)['body']['status'],'unqualified');self.assertEqual(v2.receive_proposal(p,b,empty).status,'verified_proposal_refusal')
  self.assertIsNone(v2.receive_proposal(v2.issue_proposal(b,r,top_k=1),b,r,top_k=2).canonical)
