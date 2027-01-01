import unittest
from ..purple_hkb_unified_carrier_jan01 import bridge as ref
from ..purple_hkb_public_interface_jan01.test_interface import boot,add,key
from ..purple_hkb_unified_carrier_jan01.test_bridge import compact,sample
from ..purple_hkb_public_interface_jan01.interface import Revoke
from ..hkb.body import _receipt
from ..hkb.bound_world import HOME
from ..hkb.superposition import _probe
from ..hkb.lattice import Field
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from .bridge import Endpoint,pack_snapshot
class Tests(unittest.TestCase):
 def test_exact_v1_wire_on_five_carriers(self):
  for t in ('stock','hybrid','budget','compact','flat'):
   w,b=boot(t,20501)if t in ('stock','hybrid','budget')else compact(20501,t);q,r=sample(w);a=Endpoint(b);z=Endpoint(b);self.assertIsNot(a.session,z.session)
   routes=(r[0],Route(HOME,'sense','agent','patient',Field(r[0].cue.rows[:2])))
   for rr in (r,routes):
    for p in ({'top_k':1},{'top_k':4,'max_pages':256},{'min_coverage':1.0,'max_score':.1}):
     original=ref.issue_proposal(b,rr,**p);fast=a.issue_proposal(rr,**p);self.assertEqual(original,fast);self.assertEqual(ref.pack_snapshot(original),pack_snapshot(fast));self.assertEqual(z.receive_proposal(fast,rr,**p),ref.receive_proposal(original,b,rr,**p));self.assertEqual(z.receive_proposal(pack_snapshot(fast),rr,**p).canonical,fast)
 def test_hidden_competitor_ambiguous_even_top1_and_forged_view(self):
  for rep in ('compact','flat'):
   w,b=compact(20503,rep);q,r=sample(w);b.write(add(w));e=Endpoint(b);f=e.issue_proposal(r,top_k=1);x=ref.parse(f);self.assertEqual(x['body']['status'],'ambiguous');self.assertEqual(x['body']['routes'][0]['candidate'],None);self.assertGreater(x['body']['routes'][0]['eligible'],1)
   x['body']['routes'][0]['eligible']=1;x['body']['status']='candidate_only';x['body']['selected']=[0,x['body']['routes'][0]['hits'][0]['address']];x['body']['routes'][0]['candidate']=x['body']['selected'][1];x['binding']['frame_sha']=ref.sha(ref.encode(x['body']));forged=ref.encode(x);self.assertIsNone(e.receive_proposal(pack_snapshot(forged),r,top_k=1).canonical)
 def test_source_only_epoch_rebind_and_stale_receiver(self):
  w,b=compact(20505);q,r=sample(w);old=Endpoint(b);raw=old.issue_proposal(r);b.write((add(w)[0],));self.assertEqual(old.pin[1:],b._state()[1:]);self.assertRaises(ValueError,old.issue_proposal,r);new=Endpoint(b);self.assertEqual(new.receive_proposal(raw,r).status,'stale_or_wrong_directory');current=new.issue_proposal(r);self.assertEqual(old.receive_proposal(current,r).status,'stale_endpoint')
 def test_pending_typed_refusal_no_geometry(self):
  for t in ('budget','compact'):
   if t=='budget':w,b=boot(t,20507,'tight')
   else:w,b=compact(20507);cap=b.allocation()['combined'];w,b=compact(20507,'compact',cap)
   q,r=sample(w);old=Endpoint(b);b.write(add(w));e=Endpoint(b);self.assertIsNone(e.session);a=e.issue_proposal(r);self.assertEqual(a,ref.issue_proposal(b,r));self.assertEqual(e.receive_proposal(a,r).status,'verified_proposal_refusal');self.assertIsNone(ref.parse(a)['binding']['memory_generation']);self.assertRaises(ValueError,old.issue_proposal,r)
   if t=='compact':b.resume(budget=500000);self.assertRaises(ValueError,e.issue_proposal,r);self.assertEqual(Endpoint(b).receive_proposal(a,r).status,'stale_or_wrong_directory')
 def test_wrong_kind_policy_source_and_foreign_session(self):
  w,b=compact(20509);q,r=sample(w);e=Endpoint(b);x=e.issue_proposal(r,top_k=1);self.assertIsNone(e.receive_proposal(x,r,top_k=2).canonical);self.assertEqual(e.receive_proposal(ref.issue_read(b,q),r).status,'wrong_kind');w2,b2=compact(20511);e2=Endpoint(b2);self.assertEqual(e2.receive_proposal(x,r,top_k=1).status,'stale_or_wrong_directory')
  e.session=e2.session;self.assertRaises(ValueError,e.issue_proposal,r)
 def test_live_source_proof_no_authority(self):
  w,b=compact(20513);q,r=sample(w);e=Endpoint(b);a=e.issue_proposal(r);v=e.receive_proposal(a,r);self.assertFalse(v.source_authority or v.proposal_authority or v.execution_permitted);self.assertIsNone(ref.parse(a)['lanes']['yellow']['answer']);pin=_receipt(w.body._active['obs-held-0.red'][0]);b.write((Revoke(pin),));self.assertRaises(ValueError,e.issue_proposal,r)
