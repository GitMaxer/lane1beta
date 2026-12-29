import unittest
from context_relations import ContextGrounding,ScopedStep,ContextPlanner,ScopedModels
from run_wave3 import synthetic,query,truth,run,marker,SHIFT,SWAP,BACK,CONFLICT,POOLED

class ContextTests(unittest.TestCase):
 def setUp(self):
  self.ids,self.ground,self.mentions,self.geometry,self.inv,self.sizes,self.raw,self.obs,self.commands,self.ctxg=synthetic(163,.12)
  self.p=ContextPlanner(self.ids,self.ground,self.ctxg,self.obs,self.commands)
  self.m=ScopedModels(self.raw,self.obs,POOLED,'local_chart')
 def test_local_partial_and_full_charts(self):
  for c in ('luma','rava','nova','dune'):self.assertEqual(self.m.charts[c].status,'learned_chart')
  self.assertEqual(sorted(self.m.charts['dune'].sizes),[3,4]);self.assertNotEqual(self.m.charts['mir'].status,'learned_chart')
  g=ScopedModels(self.raw,self.obs,POOLED,'global_chart');self.assertNotEqual(g.global_chart.status,'learned_chart')
 def test_context_alias_homonym_disambiguated_by_learned_span(self):
  uid=next(g.identity for g in self.ground if g.alias=='nova')
  raw=query(self.mentions,uid,(('luma',SHIFT),));root,plan,status=self.p.parse(raw);self.assertEqual((root,plan,status),(uid,(('luma',SHIFT),),'ok'))
  raw2=query(self.mentions,uid,(('nova',SHIFT),));root,plan,status=self.p.parse(raw2);self.assertEqual((root,plan,status),(uid,(('nova',SHIFT),),'ok'))
  out=self.m.infer(self.p,raw2);self.assertIsNone(out.identity);self.assertEqual(out.status,'no_context_relation_support')
 def test_same_cue_different_contexts(self):
  uid=next(u for u in self.ids if truth(self.geometry,self.inv,self.sizes,u,(('luma',SHIFT),))[0]!=truth(self.geometry,self.inv,self.sizes,u,(('rava',SHIFT),))[0]);a=self.m.infer(self.p,query(self.mentions,uid,(('luma',SHIFT),)));b=self.m.infer(self.p,query(self.mentions,uid,(('rava',SHIFT),)));self.assertNotEqual(a.identity,b.identity);self.assertEqual(a.identity,truth(self.geometry,self.inv,self.sizes,uid,(('luma',SHIFT),))[0]);self.assertEqual(b.identity,truth(self.geometry,self.inv,self.sizes,uid,(('rava',SHIFT),))[0])
 def test_context_chain_uses_stable_identity_not_coordinate_label(self):
  uid=self.ids[0];steps=(('luma',SHIFT),('rava',SWAP),('luma',BACK));r=self.m.infer(self.p,query(self.mentions,uid,steps));target,status,path,_=truth(self.geometry,self.inv,self.sizes,uid,steps);self.assertEqual(r.identity,target);self.assertEqual(r.path,path);self.assertEqual(r.completed_contexts,('luma','rava','luma'))
 def test_context_switch_identity_missing(self):
  uid=next(u for u in self.ids if truth(self.geometry,self.inv,self.sizes,u,(('luma',SHIFT),))[0]not in self.geometry['dune']);steps=(('luma',SHIFT),('dune',SHIFT));target,status,path,failed=truth(self.geometry,self.inv,self.sizes,uid,steps);r=self.m.infer(self.p,query(self.mentions,uid,steps));self.assertIsNone(r.identity);self.assertEqual((r.status,r.path,r.failed_step),(status,path,failed))
 def test_conflict_is_local_not_global_poison(self):
  a=self.inv['luma'][(0,0)];b=self.inv['rava'][(0,0)];r=self.m.infer(self.p,query(self.mentions,a,(('luma',CONFLICT),)));s=self.m.infer(self.p,query(self.mentions,b,(('rava',CONFLICT),)));self.assertEqual(r.status,'contradictory_observations');self.assertIsNone(r.identity);self.assertEqual(s.identity,self.inv['rava'][(1,0)])
 def test_unseen_context_relation_abstains_despite_chart(self):
  uid=self.ids[0];r=self.m.infer(self.p,query(self.mentions,uid,(('nova',SHIFT),)));self.assertEqual(r.status,'no_context_relation_support');self.assertIsNone(r.identity)
 def test_ambiguous_context_marker_refuses(self):
  extra=[ContextGrounding('luma',('under','same')),ContextGrounding('rava',('under','same'))];p=ContextPlanner(self.ids,self.ground,[*self.ctxg,*extra],self.obs,self.commands);uid=self.ids[0];r=self.m.infer(p,('please',*self.mentions[uid],'under','same',*SHIFT,'now'));self.assertEqual(r.status,'ambiguous_unconsumed_context');self.assertIsNone(r.identity)
 def test_context_absence_partial_and_unknown(self):
  uid=self.ids[0]
  for raw in (('please',*self.mentions[uid],*SHIFT,'now'),('please',*self.mentions[uid],'under',*SHIFT,'now'),('please',*self.mentions[uid],'under','unknown',*SHIFT,'now')):
   self.assertIsNone(self.m.infer(self.p,raw).identity)
 def test_nonproduct_context_never_guesses_chart_answer(self):
  uid=self.inv['mir'][(0,2)];r=self.m.infer(self.p,query(self.mentions,uid,(('mir',SHIFT),)));self.assertEqual(r.status,'sensory_chart_unavailable');self.assertIsNone(r.identity)
 def test_malformed_observed_context_step(self):
  missing=next(u for u in self.ids if u not in self.geometry['dune']);a=self.inv['dune'][(0,0)]
  with self.assertRaises(ValueError):ScopedModels(self.raw,[*self.obs,ScopedStep('dune',SHIFT,a,missing)],POOLED,'local_chart')
 def test_actual_entrypoint_comparisons(self):
  r=run(163,.12);x=r['comparison'];self.assertEqual(x['local_chart']['cross_context_chain']['correct'],32);self.assertEqual(x['dense']['cross_context_chain']['correct'],32);self.assertEqual(x['global_chart']['cross_context_chain']['abstained'],32);self.assertEqual(x['local_chart']['nonproduct_negative']['abstained'],21);self.assertEqual(x['dense']['nonproduct_negative']['wrong'],21)
if __name__=='__main__':unittest.main()
