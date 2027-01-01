import unittest
from unittest.mock import patch
from ..hkb.superposition import Memory,_probe
from ..hkb.contract import encode,decode
from ..hkb.bound_world import report
from ..hkb.body import _receipt
from ..purple_hkb_public_interface_jan01.test_interface import add,key
from ..purple_hkb_public_interface_jan01.interface import Write,Revoke
from ..purple_hkb_unified_carrier_jan01.test_bridge import sample
from ..purple_hkb_fast_bridge_jan01.bridge import Endpoint
from ..purple_hkb_checkpoint_jan01.checkpoint import digest
from .test_gate import boot
from .checkpoint import capture,restore
class Tests(unittest.TestCase):
 def test_exact_persistent_live_checkpoint(self):
  for rep in ('compact','flat'):
   w,b=boot(20751,rep);q,r=sample(w);b.write(add(w));b.write((Revoke(_receipt(w.body._active['dup.red'][0])),));cp=capture(b);wire=Endpoint(b).issue_proposal(r)
   with patch.object(Memory,'acquire',side_effect=AssertionError('raw memory construction')),patch('experiments.knowledge_core_unification.purple_hkb_persistent_sole_jan01.gate.materialize',side_effect=AssertionError('cold planner')):c=restore(cp.raw,expected_sha256=cp.sha256)
   self.assertEqual(capture(c).raw,cp.raw);self.assertEqual(c.owner._atlas._state.seal,b.owner._atlas._state.seal);self.assertEqual(c.read(q),b.read(q));self.assertEqual(Endpoint(c).receive_proposal(wire,r).canonical,wire)
   op=Write(report('obs-held-0','red','held-0',w.states['held-0'],revision=1),0);self.assertEqual(c.write((op,)),b.write((op,)));self.assertEqual(capture(c).raw,capture(b).raw)
 def test_exact_pending_persistent_source_restore(self):
  w,b=boot(20753);cap=b.allocation()['combined'];w,b=boot(20753,cap=cap);q,r=sample(w);ops=add(w);p=b.write(ops);self.assertEqual(p.status,'source_committed_memory_pending');cp=capture(b,pending_operations=ops);c=restore(cp.raw,expected_sha256=cp.sha256);self.assertEqual(capture(c,pending_operations=ops).raw,cp.raw);self.assertEqual(c.owner._atlas._state.seal,b.owner._atlas._state.seal);self.assertFalse(c.issued.current());self.assertEqual(c.read(q),b.read(q));self.assertEqual(c.resume(),b.resume());self.assertEqual(c.resume(budget=500000),b.resume(budget=500000));self.assertEqual(capture(c).raw,capture(b).raw)
 def test_rehashed_forged_current_and_prior_atlas(self):
  w,b=boot(20755);cp=capture(b)
  for case in ('prior','current'):
   x=decode(cp.raw,64<<20);obj=x['prior']if case=='prior'else x;obj['atlas_root']='0'*64;raw=encode(x);self.assertRaises(ValueError,restore,raw,expected_sha256=digest(raw))
 def test_expected_pin_rejects_rollback(self):
  w,b=boot(20757);old=capture(b);b.write(add(w));new=capture(b);self.assertRaises(ValueError,restore,old.raw,expected_sha256=new.sha256)
