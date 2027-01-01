import unittest
from unittest.mock import patch
from ..purple_hkb_unified_carrier_jan01.test_bridge import compact,sample
from ..purple_hkb_unified_carrier_jan01 import bridge
from ..purple_hkb_public_interface_jan01.test_interface import add,key
from ..purple_hkb_public_interface_jan01.interface import Write,Revoke
from ..hkb.bound_world import report
from ..hkb.body import _receipt
from ..hkb.superposition import Memory,_probe
from ..purple_compact_sole_jan01.carrier import CompactM,digest as m_digest,header
from .checkpoint import capture,restore,digest,decode,encode

class Tests(unittest.TestCase):
 def test_live_exact_compact_and_flat_no_cold_planner(self):
  for rep in ('compact','flat'):
   w,b=compact(20321,rep);q,r=sample(w);old=b.read(q);b.write(add(w));b.write((Revoke(_receipt(w.body._active['dup.red'][0])),));cp=capture(b);before=bridge.issue_proposal(b,r)
   with patch.object(Memory,'acquire',side_effect=AssertionError('raw M')),patch('experiments.knowledge_core_unification.purple_compact_sole_jan01.gate.materialize',side_effect=AssertionError('cold planner')):c=restore(cp.raw,expected_sha256=cp.sha256)
   self.assertIs(type(c.issued.memory),CompactM);self.assertEqual(c._state(),b._state());self.assertEqual(c.owner.dumps(),b.owner.dumps());self.assertEqual(capture(c).raw,cp.raw);self.assertEqual(bridge.receive_proposal(before,c,r).status,'verified_resonance_only');self.assertEqual(c.read(q),b.read(q));self.assertFalse(c.verify_read(old,q))
   rev=Write(report('obs-held-0','red','held-0',w.states['held-0'],revision=1),0);self.assertEqual(b.write((rev,)),c.write((rev,)));self.assertEqual(capture(b).raw,capture(c).raw)
 def test_pending_budget_restore_no_stale_M(self):
  for rep in ('compact','flat'):
   w,b=compact(20323,rep);cap=b.allocation()['combined'];w,b=compact(20323,rep,cap);q,r=sample(w);before=b.read(q);ops=add(w);p=b.write(ops);self.assertEqual(p.status,'source_committed_memory_pending');cp=capture(b,pending_operations=ops);c=restore(cp.raw,expected_sha256=cp.sha256);self.assertEqual(capture(c,pending_operations=ops).raw,cp.raw);self.assertEqual(c.read(_probe(key('duplicate')).wire()),b.read(_probe(key('duplicate')).wire()));self.assertFalse(c.issued.current());self.assertFalse(c.verify_read(before,q));self.assertEqual(c.propose(r).status,'pending_memory');self.assertEqual(c.resume(),b.resume());self.assertEqual(c.resume(budget=500000),b.resume(budget=500000));self.assertEqual(capture(b).raw,capture(c).raw)
 def test_rehashed_omitted_sole_page_refused(self):
  w,b=compact(20325,'compact');m=b.issued.memory;cp=capture(b);o=decode(cp.raw,64<<20);o['prior']['pages'].pop();g=m_digest(header(m.owner,m.policy,m.pages[:-1]));o['generation']=o['prior']['generation']=g;data=encode(o)
  with self.assertRaises(ValueError):restore(data,expected_sha256=digest(data))
 def test_external_pin_and_forged_source(self):
  w,b=compact(20327,'flat');cp=capture(b);b.write(add(w));now=capture(b)
  with self.assertRaises(ValueError):restore(cp.raw,expected_sha256=now.sha256)
  o=decode(now.raw,64<<20);o['directory']='0'*64;data=encode(o)
  with self.assertRaises(ValueError):restore(data,expected_sha256=digest(data))
 def test_pending_batch_and_prepared_transactions(self):
  w,b=compact(20331);p=b.prepare(b.issued,add(w));self.assertRaises(ValueError,capture,b);b.cancel(p);cap=b.allocation()['combined'];w,b=compact(20331,'compact',cap);ops=add(w);b.write(ops);self.assertRaises(ValueError,capture,b);x=decode(capture(b,pending_operations=ops).raw,64<<20);x['pending']['proofs'][0][4]='0'*64;data=encode(x);self.assertRaises(ValueError,restore,data,expected_sha256=digest(data))
