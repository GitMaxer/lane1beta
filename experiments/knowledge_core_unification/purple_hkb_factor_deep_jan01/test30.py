import unittest,json
from types import MappingProxyType
from source30strict import *
from deep30strict import *
from bench29 import theta
from carrier29 import CarrierAdapter
from public29 import Flat
from bench30strict import separated
from experiments.knowledge_core_unification.hkb.body import _receipt
from experiments.knowledge_core_unification.hkb.superposition import _probe
class Tests(unittest.TestCase):
 def make(self,mode='persistent'):
  w=build(80201,mode);a=CarrierAdapter(w,theta());p=FactorPublic(a);return w,a,p,StrictPathPublic(p),{k:PathCue(v) for k,v in panel(w).items()}
 def ans(self,pp,q):return json.loads(pp.solve(q))
 def test_actual_same_context_and_same_endpoint_path_ambiguity(self):
  w,a,p,pp,q=self.make()
  mix=self.ans(pp,q['context_mix']);roles=self.ans(pp,q['role_mix']);switch=self.ans(pp,q['switch_context']);loose=dp(graph(a,q['switch_context']))[0]
  self.assertEqual((mix['result']['status'],mix['result']['count']),('ambiguous_paths',2));self.assertEqual((roles['result']['status'],roles['result']['count']),('ambiguous_paths',16));self.assertEqual(switch['result']['status'],'unresolved_refusal');self.assertEqual(loose['status'],'candidate_only');self.assertFalse(mix['source_authority'] or mix['execution_permitted'])
  self.assertTrue(all(x[2]['destination_descriptor'] is not None for x in roles['source_evidence']))
 def test_actual_continuity_and_missing_complement(self):
  for mode in ('raw','flat','persistent'):
   w,a,p,pp,q=self.make(mode);same=self.ans(pp,q['continuity_mix']);self.assertEqual(same['result']['endpoint'],w['xs'][-1]);self.assertNotEqual(separated(p,q['continuity_mix'])['status'],'candidate_only');missing=self.ans(pp,q['missing_role']);self.assertEqual((missing['result']['status'],missing['result']['count']),('unresolved_refusal',1));self.assertTrue(any(x[2]=='unobserved_product' for x in missing['unresolved']))
   f=CarrierAdapter(w,theta());g=graph_strict(f,q['continuity_mix'],Flat(f).full,Direct(f).route);self.assertEqual(frame_strict(f,q['continuity_mix'],g,enum_strict(g)[0]),pp.solve(q['continuity_mix']))
 def test_actual_endpoint_descriptor_revoke_and_restore(self):
  w,a,p,pp,q=self.make();old=pp.solve(q['clean']);x=w['xs'][-1];tag=w['tag'];rev=tuple(Revoke(_receipt(pin)) for pin,row in w['body'].owner._active.values() if row.event=='descriptor-'+x);self.assertEqual(len(rev),2)
  change=w['body'].write(rev);self.assertEqual(change.status,'source_and_memory_current');self.assertFalse(pp.verify(old,q['clean']));self.assertEqual(p.sync_after_external()['status'],'current');res=self.ans(pp,q['clean']);self.assertEqual(res['result']['status'],'unresolved_refusal');self.assertTrue(any(z[2]=='unqualified_destination_descriptor' for z in res['unresolved']))
  c,r=w['axes'][0][0],w['axes'][1][0];prior=w['xs'][-2];read=p.read(_probe(target_key(tag,c,r,prior)).wire());self.assertEqual(read.factual['identity'],x);self.assertEqual(read.geometry['status'],'recovered');self.assertEqual(self.ans(pp,q['distant'])['result']['endpoint'],w['ys'][-1])
  ops=tuple(Write(packet('restored-descriptor-'+x,f'{tag}-witness-{g}',x,DESC['object'],DESCTARGET,EMPTY,w['markers']['object'][x],(tag,'registry',0)),None) for g in (0,1));self.assertEqual(w['body'].write(ops).status,'source_and_memory_current');p.sync_after_external();self.assertEqual(self.ans(pp,q['clean'])['result']['endpoint'],x)
 def test_actual_external_missed_transition_requires_rebuild(self):
  w,a,p,pp,q=self.make();old=pp.solve(q['clean']);it=mutations(w);_,first=next(it);w['body'].write(first);_,undo=next(it);w['body'].write(undo);self.assertFalse(pp.verify(old,q['clean']));self.assertEqual(p.sync_after_external()['status'],'rebuild_required');self.assertEqual(self.ans(pp,q['clean'])['status'],'rebuild_required');before=len(w['body'].owner._journal);new=StrictPathPublic(p.rebuild_factor_view());self.assertEqual(self.ans(new,q['clean'])['result']['status'],'candidate_only');self.assertEqual(len(w['body'].owner._journal),before)
 def test_actual_pending_cap_then_external_reissue(self):
  w,a,p,pp,q=self.make();old=pp.solve(q['missing_role']);g=w['body'].gate;cap=g.combined_budget;g.combined_budget=g.allocation()['combined'];c=w['axes'][0][0];r=w['axes'][1][2];j=w['depth']//2;obj=w['xs'][j];tag=w['tag'];ops=tuple(Write(packet('new-missing-role',f'{tag}-witness-{i}',obj,r,w['xs'][j+1],EMPTY,w['base_fields'][obj],(tag,c,0)),None) for i in (0,1));change=w['body'].write(ops);self.assertEqual(change.status,'source_committed_memory_pending');self.assertEqual(self.ans(pp,q['missing_role'])['status'],'pending_memory');self.assertEqual(p.sync_after_external()['status'],'pending_memory');self.assertFalse(pp.verify(old,q['missing_role']))
  read=p.read(_probe(target_key(tag,c,r,obj)).wire());self.assertEqual((read.factual['status'],read.geometry['status']),('observed','pending_memory'))
  self.assertEqual(w['body'].resume(budget=cap).status,'source_and_memory_current');before=len(w['body'].owner._journal);self.assertEqual(p.sync_after_external()['status'],'current');self.assertEqual(len(w['body'].owner._journal),before);new=self.ans(pp,q['missing_role']);self.assertEqual((new['result']['status'],new['result']['count']),('ambiguous_paths',2))
 def test_proof_tamper_and_missing_descriptor_roster(self):
  w,a,p,pp,q=self.make();wire=pp.solve(q['role_mix']);old=json.loads(wire);old['result']['count']=1;old['result']['status']='candidate_only';self.assertFalse(pp.verify(encode(old),q['role_mix']));self.assertFalse(pp.verify(wire[:-1],q['role_mix']))
  rs=dict(a.routes);del rs[(w['axes'][0][0],w['axes'][1][1],w['xs'][0])];a.routes=MappingProxyType(rs);self.assertEqual(self.ans(pp,q['role_mix'])['status'],'proof_or_budget_refused')
 def test_actual_source_cycle_and_aba(self):
  w,a,p,pp,q=self.make();it=mutations(w);old=pp.solve(q['clean']);oldmid=None
  for phase,ops in it:
   before=a.state;w['body'].write(ops);self.assertEqual(p.sync_after_external()['status'],'current')
   if phase=='cycle':self.assertEqual(self.ans(pp,q['clean'])['result']['status'],'cyclic_refusal')
   if phase=='same_cas_aba':
    self.assertEqual(before[1:],a.state[1:]);self.assertGreater(a.state[0],before[0]);self.assertFalse(pp.verify(oldmid,q['clean']))
   oldmid=pp.solve(q['clean'])
 def test_typed_bounds(self):
  _,a,p,pp,q=self.make();self.assertRaises(ValueError,lambda:PathCue(()));self.assertRaises(ValueError,lambda:PathCue(q['clean'].cues*3));self.assertRaises(ValueError,lambda:PathCue((dict(),)));self.assertFalse(pp.verify(b'fake',q['clean']))
if __name__=='__main__':unittest.main()
