import unittest
from dataclasses import replace
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.bound_world import paired
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA,FEATURES,collect
from ..purple_hkb_fast_tape_jan01.fixture import ops,duplicate,LEAK_IDS,revision
from ..purple_hkb_fast_tape_jan01.tape import Tape
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate,PersistentAtlas,CodecPolicy
from ..purple_hkb_public_interface_jan01.interface import Write,Revoke
from .observer import Observer,derive

def boot(seed=20801,rep='compact',cap=2000000):
 w=World(seed);samples=[w.fit[0],w.fit[1],w.cal[0]];o=KnowledgeBody('same-owner-'+str(seed),[i for s in samples for i in s.ids]+list(LEAK_IDS),SCHEMA);w.install(o,samples[:2],(0,1,2),'fit');w.install(o,samples[2:],(0,1,2),'cal');PersistentAtlas.attach(o);b=PersistentCompactGate(o,CodecPolicy(tuple(sorted(SCHEMA)),seed,representation=rep,locality='context'if rep=='compact'else'direct',column_cache_budget=1<<20,decision_cache_budget=1<<19),cap);return w,samples,o,b,Observer(b)
def competing(s,event='compete'):
 return tuple(Write(paired(event,'fit-'+g,'fit',s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=('lab',s.context,s.time)),None)for g in ('red','blue'))
def orphan(s,event='unrelated',time=999):return tuple(Write(paired(event,'fit-'+g,'fit',LEAK_IDS[0],s.target_pred,LEAK_IDS[1],s.states[2],s.states[3],place=('lab',s.context,time)),None)for g in ('red','blue'))

class Tests(unittest.TestCase):
 def exact(self,b,obs):
  self.assertTrue(obs.tape.current());c=Tape(b.owner);self.assertTrue(obs.tape.exact(c));self.assertEqual(obs.tape.global_proof(),c.global_proof())
 def test_exact_local_revision_and_source_shared_tape(self):
  for rep in ('compact','flat'):
   w,s,o,b,obs=boot(20803,rep);self.assertIs(b.owner,obs.tape.owner);self.exact(b,obs);self.assertEqual(len(obs.tape.chains),3);defs=obs.tape.roots_for(8);z,v=obs.write(tuple(revision(s[0],1,0,.2)));self.assertEqual(z.status,'source_and_memory_current');self.assertTrue(v.law_ready);self.assertNotEqual(obs.tape.roots_for(8),defs);self.exact(b,obs)
 def test_optional_partition_failure_source_still_commits(self):
  w,s,o,b,obs=boot(20805);old=obs.tape;j=o.dumps();change,status=obs.write(tuple(ops([duplicate(w)])));self.assertEqual(change.status,'source_and_memory_current');self.assertEqual(status.status,'source_tape_pending');self.assertIsNone(obs.tape);self.assertIn('duplicate context cell',status.reason);self.assertNotEqual(o.dumps(),j);self.assertFalse(old.current());self.assertTrue(b.issued.current())
  bad=duplicate(w);rv=tuple(Revoke(_receipt(p))for p,row in o._active.values() if row.event.startswith(bad.tag+'-event'));self.assertEqual(len(rv),6);z,v=obs.write(rv);self.assertEqual(z.status,'source_and_memory_current');self.assertFalse(v.tape_current);self.assertTrue(obs.rebuild().law_ready);self.assertFalse(old.current());self.exact(b,obs)
 def test_same_cas_hidden_competitor_aba_forces_versions(self):
  w,s,o,b,obs=boot(20807);t=obs.tape;prior=t.roots;versions=t.versions;before=b._state();ops0=competing(s[0]);tmp=KnowledgeBody.loads(o.dumps());
  for op in ops0:tmp.write(op.packet,expected_prior=op.expected_prior)
  rv=tuple(Revoke(_receipt(tmp._active['compete.fit-'+g][0]))for g in ('red','blue'));z,v=obs.write(ops0+rv);self.assertTrue(v.law_ready);self.assertEqual(before[1:],b._state()[1:]);self.assertEqual(b._state()[0],before[0]+4);self.assertEqual(tuple(x.sem if x else None for x in t.roots),tuple(x.sem if x else None for x in prior));self.assertIn(8,v.forced_aba_features);self.assertGreater(t.versions[0],versions[0]);self.exact(b,obs)
 def test_unrelated_preserves_exact_roots_and_rollback(self):
  w,s,o,b,obs=boot(20809);t=obs.tape;roots=t.roots;versions=t.versions;z,v=obs.write(orphan(s[0]));self.assertTrue(v.law_ready);self.assertEqual(t.versions,versions);self.assertTrue(all(x is y for x,y in zip(t.roots,roots)));snapshot=b._state();tok=t.token;op=revision(s[0],1,0,.2)[0]
  with self.assertRaises((ValueError,TypeError)):obs.write((op,Write(op.packet,-1)))
  self.assertEqual(b._state(),snapshot);self.assertIs(t.token,tok);self.exact(b,obs)
 def test_missed_transition_requires_explicit_rebuild(self):
  w,s,o,b,obs=boot(20811);old=obs.tape;b.write(orphan(s[0],'u1',991));b.write(orphan(s[1],'u2',992));status=obs.sync();self.assertFalse(status.tape_current);self.assertIn('missed source transition',status.reason);self.assertFalse(old.current());self.assertTrue(obs.rebuild().law_ready);self.assertFalse(old.current());self.exact(b,obs)
 def test_missing_event_closure_refuses(self):
  w,s,o,b,obs=boot(20813);b.write(competing(s[0]));d=b.transition;forged=replace(d,events=());b.transition=forged;status=obs.sync();self.assertFalse(status.tape_current);self.assertIn('omitted authenticated event closure',status.reason);self.assertTrue(b.issued.current())
 def test_pending_memory_tape_source_current_not_law_ready(self):
  w,s,o,b,obs=boot(20815);cap=b.allocation()['combined'];w,s,o,b,obs=boot(20815,cap=cap);z,v=obs.write(orphan(s[0]));self.assertEqual(z.status,'source_committed_memory_pending');self.assertTrue(v.tape_current);self.assertFalse(v.law_ready);self.assertEqual(b.resume(budget=2000000).status,'source_and_memory_current');self.assertTrue(obs.sync().law_ready);self.exact(b,obs)

 def test_explicit_rebuild_retires_old_tape_even_same_epoch(self):
  w,s,o,b,obs=boot(20817);old=obs.tape;state=b._state();self.assertTrue(old.current());self.assertTrue(obs.rebuild().law_ready);self.assertEqual(b._state(),state);self.assertFalse(old.current());self.assertIsNot(old,obs.tape);self.exact(b,obs)
