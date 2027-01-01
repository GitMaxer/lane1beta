import unittest,json
from source33 import *
from guard33 import *
from transfer32 import fit_policy,model_result,prepare_transfer
from bench29 import theta
from carrier29 import CarrierAdapter
from public29 import FactorPublic
from path31 import BridgePublic
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.cap,_=fit_policy();cls.cal,_=calibrate_guard(cls.cap)
 def make(self):
  w=build(80511);a=CarrierAdapter(w,theta());bp=BridgePublic(FactorPublic(a));v=CompatibilityView(self.cap,self.cal,bp);p=GuardPublic(v);return w,a,bp,v,p
 def query(self,w,related=True):
  t=w['drift_type'];r=next(x for x in w['panel'] if x['variant']=='clean' and not x['adversarial'] and (x['expected']==t and w['rival_type'] in x['pair'] if related else t not in x['pair']))
  return TransferCue(path_cue(w,r['pair']),w['s1'],r['measurement'])
 def change(self,w,bp,v,p,q,ops):
  old=p.solve(q);self.assertEqual(w['body'].write(ops).status,'source_and_memory_current');self.assertEqual(json.loads(p.solve(q))['result']['status'],'explicit_rebind_required');self.assertFalse(p.verify(old,q));n=len(w['body'].owner._journal);self.assertEqual(bp.sync_after_external()['status'],'current');self.assertEqual(json.loads(p.solve(q))['result']['status'],'explicit_rebind_required');self.assertEqual(v.rebind()['status'],'current');self.assertEqual(len(w['body'].owner._journal),n)
 def test_actual_swap_all_relevant_rivals_and_restore(self):
  w,a,bp,v,p=self.make();q=self.query(w);initial=json.loads(p.solve(q))['result'];t=w['drift_type'];key=w['bridge_pairs'][t][0];event=f'bridge-exemplar-{t}';self.change(w,bp,v,p,q,revision(w,event,*w['swapped_exemplar'])+drift_measurement_ops(w));prep=prepare_transfer(bp,q);base=model_result(self.cap,prep,'sparse');r=guarded(v,prep,base,'discriminative');self.assertEqual(prep['path_result']['status'],'ambiguous_paths');self.assertFalse(v.entries[key].compatible['absolute_compatible']);self.assertIn(key,r['blockers']);self.assertIsNone(r['preferred']);self.assertEqual(r['rank'],base['rank'])
  self.change(w,bp,v,p,q,revision(w,event,*w['bridge_fields'][t])+drift_measurement_ops(w,True));self.assertEqual(json.loads(p.solve(q))['result'],initial)
 def test_actual_uniform_exemplar_discrimination_not_fit_alone(self):
  w,a,bp,v,p=self.make();q=self.query(w);t=w['drift_type'];key=w['bridge_pairs'][t][0];self.change(w,bp,v,p,q,revision(w,f'bridge-exemplar-{t}',*w['uniform_exemplar'])+drift_measurement_ops(w));e=v.entries[key].compatible;self.assertFalse(e['discriminative_compatible']);self.assertEqual(json.loads(p.solve(q))['result']['status'],'current_exemplar_guard_abstain');self.assertIn(list(key),json.loads(p.solve(q))['result']['blockers'])
 def test_unrelated_actual_rivals_not_globally_blocked(self):
  w,a,bp,v,p=self.make();q=self.query(w,False);initial=json.loads(p.solve(q))['result'];t=w['drift_type'];self.change(w,bp,v,p,q,revision(w,f'bridge-exemplar-{t}',*w['swapped_exemplar'])+drift_measurement_ops(w));self.assertEqual(json.loads(p.solve(q))['result'],initial)
 def test_actual_ABA_explicit_current_rebind_and_tamper(self):
  w,a,bp,v,p=self.make();q=self.query(w);initial=json.loads(p.solve(q))['result'];old=a.state;t=w['drift_type'];c0=w['axes'][0][0];dest=w['axes'][0][t+1];x=w['xs'][w['s1']];before,after=w['bridge_fields'][t];rep=KnowledgeBody.loads(w['body'].owner.dumps());op=Write(packet('guard-ABA-temp','guard-ABA-witness',c0,BRIDGE[t],dest,before,after,(w['tag']+'-outside',x,1)),None);pin=rep.write(op.packet,expected_prior=None).receipt;del rep
  self.change(w,bp,v,p,q,(op,Revoke(pin)));self.assertEqual(a.state[1:],old[1:]);self.assertGreater(a.state[0],old[0]);self.assertEqual(json.loads(p.solve(q))['result'],initial)
  e=next(iter(v.entries.values()));e.compatible['discriminative_compatible']=not e.compatible['discriminative_compatible'];self.assertRaises(ValueError,v.current)
 def test_z_actual_calibration_support_revoke_cannot_rebind(self):
  w,a,bp,v,p=self.make();q=self.query(w);old=p.solve(q);s=self.cal.supports[0];sid=s.refs[0].source_ids[0];pin=s.body.owner._active[sid][0]
  from experiments.knowledge_core_unification.hkb.body import _receipt
  self.assertEqual(s.body.write((Revoke(_receipt(pin)),)).status,'source_and_memory_current');self.assertEqual(self.cal.current(),'support_invalidated');self.assertEqual(json.loads(p.solve(q))['result']['status'],'explicit_rebind_required');self.assertFalse(p.verify(old,q));self.assertRaises(ValueError,v.rebind)
if __name__=='__main__':unittest.main()
