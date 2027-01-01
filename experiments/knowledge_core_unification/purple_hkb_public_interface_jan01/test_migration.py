import unittest
from dataclasses import replace
from unittest.mock import patch
from .migration import Migrator,OWNER_ATTRS
from .test_interface import boot,key,add
from .interface import Revoke
from ..hkb.body import _receipt
from ..hkb.bound_world import HOME
from ..hkb.joint import factual
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from ..hkb.superposition import _probe
from ..purple_hkb_delta_issuance_jan01.issuance import Gate

class Tests(unittest.TestCase):
 def test_pending_budget_recover(self):
  w,b=boot('budget',18731,'tight');old=b.read(_probe(key('held-0')).wire());prior=b.gate
  pending=b.write(add(w));self.assertEqual(pending.status,'source_committed_memory_pending');j=tuple(w.body._journal);state=w.body._atlas.epoch
  m=Migrator(b);bad=m.prepare('budget',budget=1)
  with self.assertRaises(ValueError):m.commit(bad)
  self.assertIs(b.gate,prior);self.assertTrue(prior.guard.current());self.assertEqual(b.read(_probe(key('duplicate')).wire()).geometry['status'],'pending_memory')
  good=m.prepare('hybrid',width=512);res=m.commit(good)
  self.assertEqual(res.source_directory,pending.source_directory);self.assertEqual(res.source_epoch,state);self.assertEqual(res.pending_operations,pending.operations);self.assertFalse(res.source_write)
  self.assertFalse(prior.guard.current());self.assertEqual(tuple(w.body._journal),j)
  self.assertEqual(b.read(_probe(key('duplicate')).wire()).geometry['status'],'recovered')
  self.assertEqual(b.read(_probe(key('held-0')).wire()).geometry['levels'],old.geometry['levels'])
 def test_pending_exact_revoke_explicitly_uncommitted_then_repair(self):
  w,b=boot('budget',18745,'tight');q=_probe(key('held-0')).wire();old=b.read(q);cue=factual(w.body,_probe(key('held-0'))).paired;routes=(Route(HOME,'sense','agent','patient',cue),);old_candidate=b.propose(routes)
  pending=b.write(add(w));self.assertEqual(pending.status,'source_committed_memory_pending');receipt=_receipt(w.body._active['dup.red'][0]);j=tuple(w.body._journal);epoch=w.body._atlas.epoch
  with self.assertRaisesRegex(ValueError,'memory pending or stale'):b.write((Revoke(receipt),))
  self.assertEqual(tuple(w.body._journal),j);self.assertEqual(w.body._atlas.epoch,epoch);self.assertIn('dup.red',w.body._active)
  current=b.read(_probe(key('duplicate')).wire());self.assertEqual(current.factual['status'],'observed');self.assertEqual(current.geometry['status'],'pending_memory');self.assertFalse(b.verify_read(old,q));self.assertFalse(b.verify_proposal(old_candidate,routes));self.assertEqual(b.propose(routes).status,'pending_memory')
  m=Migrator(b);m.commit(m.prepare('budget',budget=20000));self.assertEqual(b.propose(routes,top_k=1).status,'ambiguous')
  change=b.write((Revoke(receipt),));self.assertEqual(change.status,'source_and_memory_current');self.assertEqual(change.operations,(('revoke',receipt),));self.assertNotIn('dup.red',w.body._active)
  cur=b.read(_probe(key('duplicate')).wire());self.assertNotEqual(cur.factual['status'],'observed');self.assertNotEqual(cur.geometry['status'],'recovered');self.assertEqual(b.propose(routes,top_k=1).status,'candidate_only');self.assertEqual(b.read(q).geometry['levels'],old.geometry['levels'])
 def test_current_reconfigure(self):
  w,b=boot('hybrid',18733);q=_probe(key('held-0')).wire();old=b.read(q);prior=b.gate;j=tuple(w.body._journal)
  m=Migrator(b);p=m.prepare('stock',width=256);res=m.commit(p);now=b.read(q)
  self.assertEqual(res.source_directory,old.source_directory);self.assertEqual(res.source_epoch,old.epoch);self.assertNotEqual(now.generation,old.generation);self.assertEqual(now.factual,old.factual);self.assertFalse(b.verify_read(old,q));self.assertFalse(prior.guard.current());self.assertEqual(tuple(w.body._journal),j)
  self.assertEqual(b.write(add(w)).status,'source_and_memory_current')
 def test_stale_forged_cancel(self):
  w,b=boot('stock',18737);m=Migrator(b);p=m.prepare('hybrid',width=512)
  with self.assertRaises(ValueError):m.commit(replace(p,width=256))
  b.write(add(w))
  with self.assertRaises(ValueError):m.commit(p)
  p=m.prepare('hybrid',width=512);m.cancel(p)
  with self.assertRaises(ValueError):m.commit(p)
 def test_same_memory_digest_but_new_source_epoch(self):
  w,b=boot('stock',18741);m=Migrator(b);p=m.prepare('hybrid',width=512)
  epoch,generation,source=b._state();b.write((add(w)[0],));e,g,s=b._state()
  self.assertGreater(e,epoch);self.assertEqual(g,generation);self.assertEqual(s,source)
  with self.assertRaises(ValueError):m.commit(p)
 def test_no_outstanding_source_commit_reconfiguration(self):
  w,b=boot('stock',18743);plan=b.gate.prepare(b.gate.issued,add(w));m=Migrator(b)
  with self.assertRaises(ValueError):m.prepare('hybrid',width=512)
  b.gate.cancel(plan);self.assertIsNotNone(m.prepare('hybrid',width=512))
 def test_failed_wrap_restores_exact_prior_identity(self):
  w,b=boot('stock',18739);prior=b.gate;refs=tuple(getattr(w.body,k) for k in OWNER_ATTRS);q=_probe(key('held-0')).wire();old=b.read(q)
  m=Migrator(b);p=m.prepare('hybrid',width=256)
  def fail_after(*args,**kwargs):Gate(*args,**kwargs);raise ValueError('simulated wrap refusal')
  with patch('experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.migration.Gate',side_effect=fail_after):
   with self.assertRaisesRegex(ValueError,'simulated wrap'):m.commit(p)
  self.assertIs(b.gate,prior);self.assertTrue(prior.guard.current());self.assertTrue(all(getattr(w.body,k)is v for k,v in zip(OWNER_ATTRS,refs)));self.assertEqual(b.read(q),old)
