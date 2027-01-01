import unittest
from dataclasses import replace
from unittest.mock import patch
from ..hkb.bound_world import world,report,HOME
from ..hkb.superposition import Memory,_probe
from ..hkb.body import _receipt,KnowledgeBody
from ..purple_compact_sole_jan01.gate import CompactGate
from ..purple_compact_sole_jan01.carrier import CompactM,CodecPolicy
from ..purple_hkb_public_interface_jan01.interface import Write,Revoke
from ..purple_hkb_public_interface_jan01.test_interface import key,add
from ..purple_hkb_unified_carrier_jan01.test_bridge import sample
from ..purple_hkb_unified_carrier_jan01 import bridge
from ..purple_hkb_fast_bridge_jan01.bridge import Endpoint
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas,bootstrap
from .gate import PersistentCompactGate

def boot(seed,rep='compact',*,persistent=True,cap=500000):
 w=world(seed,12,reserved=('duplicate',));p=CodecPolicy(('sense',),seed,representation=rep,locality='context'if rep=='compact'else'direct',column_cache_budget=1<<20,decision_cache_budget=1<<19)
 if persistent:PersistentAtlas.attach(w.body);b=PersistentCompactGate(w.body,p,cap)
 else:b=CompactGate(w.body,p,cap)
 return w,b

class Tests(unittest.TestCase):
 def test_exact_persistent_and_stock_source_m_bytes(self):
  for rep in ('compact','flat'):
   w,b=boot(20711,rep);a,z=boot(20711,rep,persistent=False);q,r=sample(w);self.assertEqual(b._state(),z._state());self.assertEqual(b.read(q),z.read(q));self.assertEqual(b.propose(r),z.propose(r));self.assertEqual(b.owner._atlas._state.seal,bootstrap(b.owner).seal)
   for model,ww in ((b,w),(z,a)):model.write(add(ww))
   self.assertEqual(b._state(),z._state());self.assertEqual(b.owner.dumps(),z.owner.dumps());self.assertEqual(bridge.issue_proposal(b,r),bridge.issue_proposal(z,r));self.assertEqual(Endpoint(b).issue_proposal(r),Endpoint(z).issue_proposal(r));self.assertEqual(b.issued.metrics['atlas_authenticated_receipts'],2)
   for model,ww in ((b,w),(z,a)):model.write((Revoke(_receipt(ww.body._active['dup.red'][0])),))
   self.assertEqual(b._state(),z._state());self.assertEqual(b.read(q),z.read(q));self.assertEqual(b.owner._atlas._state.seal,bootstrap(b.owner).seal)
 def test_single_authority_no_raw_m_or_old_atlas(self):
  w=world(20713,reserved=('duplicate',));old=w.body._atlas;pin=w.body._active['obs-held-0.red'][0];PersistentAtlas.attach(w.body);self.assertFalse(old._active);self.assertIs(w.body._active['obs-held-0.red'][0],pin)
  with patch.object(Memory,'acquire',side_effect=AssertionError('raw M construction')):
   b=PersistentCompactGate(w.body,CodecPolicy(('sense',),20713),500000);self.assertIs(type(b.issued.memory),CompactM);self.assertEqual(b.read(_probe(key('held-0')).wire()).geometry['status'],'recovered')
 def test_rollback_exact_actual_atlas_compact_state(self):
  w,b=boot(20717);before=b._state();j=w.body.dumps();s=w.body._atlas._state;d=w.body._atlas._last_delta;i=b.issued;op=add(w)[0]
  with self.assertRaises((ValueError,TypeError)):b.write((op,Write(op.packet,-1)))
  self.assertIs(w.body._atlas._state,s);self.assertIs(w.body._atlas._last_delta,d);self.assertIs(b.issued,i);self.assertEqual(b._state(),before);self.assertEqual(w.body.dumps(),j);self.assertTrue(b.issued.current())
 def test_source_only_same_m_epoch_and_hidden_competitor(self):
  w,b=boot(20719);q,r=sample(w);e=Endpoint(b);old=e.issue_proposal(r);before=b._state();b.write((add(w)[0],));self.assertEqual(before[1:],b._state()[1:]);self.assertRaises(ValueError,e.issue_proposal,r);self.assertEqual(Endpoint(b).receive_proposal(old,r).status,'stale_or_wrong_directory');b.write((add(w)[1],));p=Endpoint(b).issue_proposal(r,top_k=1);self.assertEqual(bridge.parse(p)['body']['status'],'ambiguous')
 def test_pending_budget_and_explicit_recovery(self):
  w,b=boot(20723);cap=b.allocation()['combined'];w,b=boot(20723,cap=cap);q,r=sample(w);old=b.read(q);x=b.write(add(w));self.assertEqual(x.status,'source_committed_memory_pending');self.assertFalse(b.issued.current());self.assertEqual(b.read(q).factual,old.factual);self.assertEqual(b.read(q).geometry['status'],'pending_memory');self.assertEqual(Endpoint(b).receive_proposal(Endpoint(b).issue_proposal(r),r).status,'verified_proposal_refusal');self.assertEqual(b.resume(budget=500000).status,'source_and_memory_current');self.assertEqual(b.read(_probe(key('duplicate')).wire()).geometry['status'],'recovered')
 def test_hidden_state_identity_refused(self):
  w,b=boot(20729);s=w.body._atlas._state;self.assertTrue(b.issued.current());w.body._atlas._state=replace(s);self.assertFalse(b.issued.current());self.assertRaises(ValueError,b.read,_probe(key('held-0')).wire())
