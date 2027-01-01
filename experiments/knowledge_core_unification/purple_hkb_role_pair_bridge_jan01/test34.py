import unittest,json
from types import MappingProxyType
from source34 import *
from role34 import *
from bench29 import theta
from carrier29 import CarrierAdapter
from public29 import FactorPublic
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.hkb.body import _receipt
class Tests(unittest.TestCase):
 def make(self):
  w=build(80601);a=CarrierAdapter(w,theta());p=RolePublic(FactorPublic(a));return w,a,p,panel(w)
 def result(self,p,q):return json.loads(p.solve(q))['result']
 def commit(self,w,p,ops):
  self.assertEqual(w['body'].write(ops).status,'source_and_memory_current');n=len(w['body'].owner._journal);self.assertEqual(p.sync_after_external()['status'],'current');self.assertEqual(len(w['body'].owner._journal),n)
 def test_actual_role_pair_specific_source_acquire_revoke(self):
  w,a,p,q=self.make();self.assertEqual(self.result(p,q['A'])['status'],'candidate_only');self.assertEqual(self.result(p,q['B'])['status'],'unresolved_refusal');self.assertEqual(self.result(p,q['wrong_roles'])['status'],'unresolved_refusal');g=graph_naive(a,p.index,q['B']);self.assertEqual(dp_role(g)[0]['status'],'candidate_only');self.assertRaises(ValueError,lambda:frame_role(a,p.index,q['B'],g,dp_role(g)[0]))
  self.commit(w,p,bridge_write(w,RBRIDGE[1],'actual-bridge-B'));self.assertEqual(self.result(p,q['B'])['status'],'candidate_only');self.assertEqual(self.result(p,q['ambiguous_roles'])['count'],2)
  self.commit(w,p,revoke(w,'actual-bridge-A'));self.assertEqual(self.result(p,q['A'])['status'],'unresolved_refusal');self.assertEqual(self.result(p,q['B'])['status'],'candidate_only')
 def test_actual_scope_conflict_and_known_other_role_mismatch(self):
  w,a,p,q=self.make();self.commit(w,p,bridge_write(w,RBRIDGE[1],'actual-bridge-B'));tag=w['tag'];b=RBRIDGE[0];r0=w['axes'][1][0];op=Write(packet('scope-A-conflict','weak-scope-other-witness',b,SCOPE_OUT,r0,EMPTY,w['fields'][b,SCOPE_OUT],(tag,'role-bridge-registry',0)),None);self.commit(w,p,(op,));self.assertEqual(self.result(p,q['A'])['status'],'unresolved_refusal');self.assertEqual(self.result(p,q['B'])['status'],'candidate_only');self.commit(w,p,revoke(w,'scope-A-conflict'));self.assertEqual(self.result(p,q['A'])['status'],'candidate_only')
 def test_actual_pending_cap_and_external_reissue(self):
  w,a,p,q=self.make();g=w['body'].gate;cap=g.combined_budget;g.combined_budget=g.allocation()['combined'];old=p.solve(q['B']);change=w['body'].write(bridge_write(w,RBRIDGE[1],'pending-role-B'));self.assertEqual(change.status,'source_committed_memory_pending');self.assertEqual(json.loads(p.solve(q['B']))['status'],'source_not_current');self.assertFalse(p.verify(old,q['B']));read=w['body'].read(_probe(bridge_key(w['tag'],w['node'],RBRIDGE[1],w['axes'][0][0])).wire());self.assertEqual((read.factual['status'],read.geometry['status']),('observed','pending_memory'))
  self.assertEqual(w['body'].resume(budget=cap).status,'source_and_memory_current');n=len(w['body'].owner._journal);self.assertEqual(p.sync_after_external()['status'],'current');self.assertEqual(len(w['body'].owner._journal),n);self.assertEqual(self.result(p,q['B'])['status'],'candidate_only')
 def test_forged_scope_map_and_old_proof(self):
  w,a,p,q=self.make();prior=p.solve(q['A']);fake=json.loads(prior);fake['result']['endpoint']='unattested';self.assertFalse(p.verify(encode(fake),q['A']));r=dict(p.index.scopes);r[RBRIDGE[0],SCOPE_IN]=r[RBRIDGE[1],SCOPE_IN];p.index.scopes=MappingProxyType(r);self.assertEqual(json.loads(p.solve(q['A']))['status'],'proof_or_budget_refused')
if __name__=='__main__':unittest.main()
