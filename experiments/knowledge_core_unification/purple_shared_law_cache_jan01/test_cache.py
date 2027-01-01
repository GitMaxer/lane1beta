import json,unittest
from dataclasses import replace
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.bound_world import paired
from ..purple_hkb_deep_law_jan01.histories import request
from ..purple_hkb_fast_tape_jan01.fixture import ops
from ..purple_hkb_delta_issuance_jan01.issuance import Revoke,Write
from ..purple_persistent_shared_jan01.tape_panel import setup
from ..purple_persistent_shared_jan01.body import Body
from ..purple_persistent_shared_jan01.checkpoint import export,restore,h
from ..purple_shared_law_jan01.benchmark import target_ops
from ..purple_shared_law_jan01.exchange import issue as baseline
from .cache import MetadataCache,ScopeEntry
from .exchange import issue,verify
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.w,cls.a=setup(25131,'flat',fit=3,cal=2);cls.raw=export(cls.a)
 def setUp(self):self.z=restore(self.raw,h(self.raw));self.c=MetadataCache(self.z);self.q=((request(self.w.fit[0]),17),)
 def eq(self,q=None):
  q=q or self.q;raw=issue(self.c,None,q);self.assertEqual(raw,baseline(self.z,None,q));self.assertTrue(verify(raw,self.c,None,q));return raw
 def test_cold_warm_exact(self):
  self.eq();self.eq();self.assertEqual(self.c.stats['cold_build'],1);self.assertGreater(self.c.stats['source_hit'],0)
 def test_incremental_revoke(self):
  old=self.eq();s=self.w.fit[0];self.c.transact(tuple(Revoke(_receipt(p))for p,r in self.z.owner._active.values()if r.event==s.tag+'-event-2'));v=json.loads(self.eq())['results'][0];self.assertEqual(v['result']['status'],'revoked_disputed_or_unknown_exception');self.assertEqual(self.c.stats['incremental'],1);self.assertFalse(verify(old,self.c,None,self.q));self.assertIn(request(s).target,self.c.history.targets)
 def test_source_only_weak_target(self):
  self.eq();s=self.w.fit[3];old=self.z.state();self.c.transact(target_ops(s)[:1]);new=self.z.state();self.assertGreater(new['epoch'],old['epoch']);self.assertEqual(new['generation'],old['generation']);self.assertNotEqual(new['atlas_root'],old['atlas_root']);self.assertIn(request(s).target,self.c.history.targets);q=((request(s),17),);self.assertEqual(json.loads(self.eq(q))['results'][0]['result']['status'],'revoked_disputed_or_unknown_exception')
 def test_missed_rebuild(self):
  self.eq();self.z.write(tuple(ops([self.w.fit[3]])));self.eq();self.assertEqual(self.c.stats['missed_transition'],1);self.assertEqual(self.c.stats['cold_build'],2)
 def test_forged_transition(self):
  self.eq();prior=self.z.owner._atlas._state;self.z.write(tuple(ops([self.w.fit[3]])));real=self.z.gate.transition;self.z.gate.transition=replace(real,events=());self.assertTrue(self.z.gate.transition.current());self.assertFalse(self.c.advance(prior,self.z.gate.transition));self.assertIsNone(self.c.current_pin);self.z.gate.transition=real;self.eq();self.assertEqual(self.c.stats['transition_refused'],1)
 def test_history_and_source_hash_corruption(self):
  self.eq();self.c.history=replace(self.c.history,targets=frozenset());self.eq();self.c.journal_sha='0'*64;self.eq();self.assertEqual(self.c.stats['history_corruption'],2)
 def test_pending_memory(self):
  owner=KnowledgeBody.loads(self.z.owner.dumps());self.z=Body.open(owner,self.z.gate.policy,self.z.gate.allocation()['combined'],tape=True,share_metadata=True);self.c=MetadataCache(self.z);self.eq();self.assertEqual(self.c.transact(tuple(ops([self.w.fit[3]]))).status,'source_committed_memory_pending');self.assertEqual(json.loads(self.eq())['results'][0]['result']['status'],'pending_memory');self.assertEqual(self.c.stats['incremental'],1)
 def test_budget_fallback(self):
  for n in (0,512,4096):
   self.c=MetadataCache(self.z,n);self.eq();self.assertLessEqual(self.c.accounting()['metadata_heap'],max(n,1024))
 def test_unmanaged_source_refusal(self):
  self.eq()
  with self.assertRaises(ValueError):self.z.owner._journal.append(('bad',b''))
  with self.assertRaises(ValueError):issue(self.c,None,self.q)
 def test_scope_entry_integrity(self):
  d=dict(groups={'g'},entities={'a'},events={'e'},cells={(1,2)},proof='x',counts={'fit':1,'validate':1},semantic='s',provenance='p',version=0);x=ScopeEntry.make((0,),d);self.assertEqual(x.seal,x.checksum());self.assertNotEqual(replace(x,entities=frozenset()).checksum(),x.seal);p=x.data();p['counts']['fit']=9;self.assertEqual(x.data()['counts']['fit'],1)
 def test_transient_target_aba(self):
  self.eq();s=self.w.fit[3];writes=target_ops(s);tmp=KnowledgeBody.loads(self.z.owner.dumps());
  for op in writes:tmp.write(op.packet,expected_prior=op.expected_prior)
  batch=writes+tuple(Revoke(_receipt(p))for p,r in tmp._active.values()if r.event==s.tag+'-event-2');self.c.transact(batch);q=((request(s),17),);self.assertIn(request(s).target,self.c.history.targets);self.assertEqual(json.loads(self.eq(q))['results'][0]['result']['status'],'revoked_disputed_or_unknown_exception');self.assertEqual(self.c.stats['transient_aba'],1)
