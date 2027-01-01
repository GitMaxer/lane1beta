import unittest,json
from dataclasses import replace
from types import MappingProxyType
from source31 import *
from path31 import *
from bench29 import theta
from public29 import Flat
from carrier29 import CarrierAdapter
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.hkb.body import _receipt
class Tests(unittest.TestCase):
 def make(self,mode='persistent'):
  w=build(80301,mode);a=CarrierAdapter(w,theta());bp=BridgePublic(FactorPublic(a));return w,a,bp,{k:PathCue(v) for k,v in panel(w).items()}
 def ans(self,bp,q):return json.loads(bp.solve(q))
 def result(self,bp,q):return self.ans(bp,q)['result']
 def commit(self,w,bp,ops):
  self.assertEqual(w['body'].write(ops).status,'source_and_memory_current');n=len(w['body'].owner._journal);out=bp.sync_after_external();self.assertEqual(out['status'],'current');self.assertFalse(out['source_replayed']);self.assertEqual(bp.sync_after_external()['status'],'already_current');self.assertEqual(len(w['body'].owner._journal),n)
 def test_actual_directed_object_scope_no_inferred_context(self):
  w,a,bp,q=self.make();res=self.ans(bp,q['two_switches012']);self.assertEqual(res['result']['status'],'candidate_only');self.assertEqual(len(res['bridge_evidence']),2);self.assertEqual(res['result']['endpoint'],w['xs'][-1]);self.assertFalse(res['source_authority'] or res['execution_permitted'])
  for key,proof in res['bridge_evidence']:
   self.assertEqual(tuple(proof['read']['geometry']['address']),tuple(key));self.assertEqual(proof['read']['factual']['status'],'observed');self.assertEqual(len(proof['record']['groups']),2);self.assertIsNotNone(proof['destination_context_descriptor']);self.assertFalse(proof['source_authority'])
  for k in ('reverse10','shortcut02','wrong_object','alias_wrong_object'):
   self.assertEqual(self.result(bp,q[k])['status'],'unresolved_refusal');self.assertEqual(dp_strict(graph_naive_control(a,bp.index,q[k]))[0]['status'],'candidate_only')
  self.assertEqual(dp_strict(graph_strict(a,q['switch01']))[0]['status'],'unresolved_refusal')
  g=graph_naive_control(a,bp.index,q['shortcut02']);self.assertRaises(ValueError,lambda:frame_bridge(a,bp.index,q['shortcut02'],g,dp_strict(g)[0]))
 def test_complete_packed_exact_source_receiver_all_carriers(self):
  for m in MODES:
   w,a,bp,q=self.make(m);f=CarrierAdapter(w,theta());bi=BridgeIndex(f);packed=(f.A[:,None,:]*f.O[None,:,:]).reshape(-1,f.access_width).astype(np.int8)
   for k in ('two_switches012','context_mix','shortcut02'):
    g=graph_bridge(f,bi,q[k],packed,Direct(f).route);self.assertEqual(frame_bridge(f,bi,q[k],g,enum_strict(g)[0]),bp.solve(q[k]))
 def test_bridge_witness_and_parallel_channel_weak(self):
  w,a,bp,q=self.make();it=mutations(w)
  for phase,ops in it:
   self.commit(w,bp,ops);r=self.result(bp,q['switch01'])
   if phase=='duplicate_witness':self.assertEqual((r['status'],r['count']),('candidate_only',1));self.assertEqual(len(next(x for x in bp.index.records.values() if x.key[5]==w['axes'][0][0]).groups),3)
   if phase=='duplicate01':self.assertEqual((r['status'],r['count']),('ambiguous_paths',2))
   if phase=='weak01':
    self.assertEqual((r['status'],r['count']),('unresolved_refusal',2));self.assertTrue(any(x[2]=='unqualified_bridge' for x in self.ans(bp,q['switch01'])['unresolved']));break
 def test_local_alias_and_reverse_acquisition(self):
  w,a,bp,q=self.make()
  for phase,ops in mutations(w):
   self.commit(w,bp,ops)
   if phase=='acquire_alias_bridge':self.assertEqual(self.result(bp,q['alias_wrong_object'])['endpoint'],w['ys'][-1]);self.assertEqual(self.result(bp,q['wrong_object'])['status'],'unresolved_refusal');self.assertEqual(self.result(bp,q['switch01'])['endpoint'],w['xs'][-1])
   if phase=='revoke_alias_bridge':self.assertEqual(self.result(bp,q['alias_wrong_object'])['status'],'unresolved_refusal')
   if phase=='acquire_reverse':self.assertEqual(self.result(bp,q['reverse10'])['endpoint'],w['xs'][-1])
   if phase=='revoke_reverse':self.assertEqual(self.result(bp,q['reverse10'])['status'],'unresolved_refusal');break
 def test_actual_conflict_revoke_revision_and_same_M_bridge_ABA(self):
  w,a,bp,q=self.make();c=w['axes'][0];bk=bridge_key(w['tag'],w['xs'][w['s2']],BRIDGE[0],c[1]);unrelated=bp.index.records[bk].wire();prior=None
  for phase,ops in mutations(w):
   old=a.state;bsha=bp.index.roster_sha;prior=bp.solve(q['switch01']);self.commit(w,bp,ops);self.assertFalse(bp.verify(prior,q['switch01']));self.assertEqual(bp.index.records[bk].wire(),unrelated);self.assertEqual(self.result(bp,q['switch12'])['endpoint'],w['xs'][-1])
   if phase=='conflict01':self.assertEqual(self.result(bp,q['shortcut02'])['status'],'unresolved_refusal');self.assertEqual(self.result(bp,q['switch01'])['status'],'unresolved_refusal')
   if phase=='revoke_primary':self.assertEqual(self.result(bp,q['switch01'])['status'],'unresolved_refusal')
   if phase=='revision_to02':self.assertEqual(self.result(bp,q['shortcut02'])['endpoint'],w['xs'][-1]);self.assertEqual(self.result(bp,q['switch01'])['status'],'unresolved_refusal')
   if phase=='same_cas_bridge_aba':self.assertEqual(a.state[1:],old[1:]);self.assertGreater(a.state[0],old[0]);self.assertEqual(bp.index.roster_sha,bsha);self.assertEqual(self.result(bp,q['switch01'])['status'],'candidate_only')
 def test_actual_pending_cap_and_external_reissue(self):
  w,a,bp,q=self.make();c=w['axes'][0];node=w['xs'][w['s1']];g=w['body'].gate;cap=g.combined_budget;g.combined_budget=g.allocation()['combined'];ops=writes(w,'pending-reverse',c[1],BRIDGE[2],c[0],node,w['bf']['reverse']);old=bp.solve(q['reverse10']);change=w['body'].write(ops);self.assertEqual(change.status,'source_committed_memory_pending');self.assertEqual(self.ans(bp,q['reverse10'])['status'],'pending_memory');self.assertFalse(bp.verify(old,q['reverse10']));self.assertEqual(bp.sync_after_external()['status'],'pending_memory')
  read=w['body'].read(_probe(bridge_key(w['tag'],node,BRIDGE[2],c[1])).wire());self.assertEqual((read.factual['status'],read.geometry['status']),('observed','pending_memory'))
  self.assertEqual(w['body'].resume(budget=cap).status,'source_and_memory_current');n=len(w['body'].owner._journal);self.assertEqual(bp.sync_after_external()['status'],'current');self.assertEqual(len(w['body'].owner._journal),n);self.assertEqual(self.result(bp,q['reverse10'])['endpoint'],w['xs'][-1])
 def test_actual_missed_transition_requires_rebuild(self):
  w,a,bp,q=self.make();it=mutations(w);_,first=next(it);w['body'].write(first);_,second=next(it);w['body'].write(second);self.assertEqual(bp.sync_after_external()['status'],'rebuild_required');self.assertEqual(self.ans(bp,q['switch01'])['status'],'rebuild_required');n=len(w['body'].owner._journal);new=bp.rebuild();self.assertEqual(self.result(new,q['switch01'])['status'],'candidate_only');self.assertEqual(len(w['body'].owner._journal),n)
 def test_hidden_bridge_and_forged_source_record(self):
  w,a,bp,q=self.make();prior=bp.solve(q['switch01']);r=next(iter(bp.index.records.values()));self.assertRaises(ValueError,lambda:bp.index.read(replace(r)));fake=json.loads(prior);fake['result']['count']=2;self.assertFalse(bp.verify(encode(fake),q['switch01']));self.assertFalse(bp.verify(prior[:-1],q['switch01']))
  records=dict(bp.index.records);del records[r.key];bp.index.records=MappingProxyType(records);self.assertEqual(self.ans(bp,q['switch01'])['status'],'proof_or_budget_refused')
 def test_actual_context_descriptor_missing_fails_closed(self):
  w,a,bp,q=self.make();c=w['axes'][0][1];ops=tuple(Revoke(_receipt(pin)) for pin,row in w['body'].owner._active.values() if row.event=='descriptor-'+c);self.commit(w,bp,ops);self.assertEqual(self.result(bp,q['switch01'])['status'],'unresolved_refusal')
if __name__=='__main__':unittest.main()
