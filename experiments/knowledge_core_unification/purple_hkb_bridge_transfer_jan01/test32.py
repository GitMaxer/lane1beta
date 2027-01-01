import unittest,json
from source32 import *
from transfer32 import *
from pairs32 import read_pair,Support
from model32 import *
from bench29 import theta
from carrier29 import CarrierAdapter
from public29 import FactorPublic
from path31 import BridgePublic
from experiments.knowledge_core_unification.hkb.body import _receipt
class Tests(unittest.TestCase):
 def test_actual_rank_deficient_fit_refuses_unseen_subspace(self):
  w=build_pair_world(80419,'fit',True);rows=[]
  for t,k in w['spec']:
   if t!=0:continue
   pair,status=read_pair(w['body'],k);self.assertEqual(status,'observed');rows.append((pair.before,pair.after))
  self.assertRaises(ValueError,lambda:fit_sparse(rows));self.assertRaises(ValueError,lambda:fit_dense(rows,'orthogonal'));self.assertRaises(ValueError,lambda:fit_dense(rows,'dense_ridge'))
 def test_actual_unrelated_and_relevant_support_ABA(self):
  w=build_pair_world(80417,'cal');t,k=w['spec'][0];pair,status=read_pair(w['body'],k);self.assertEqual(status,'observed');s=Support(w['body'],(pair.ref,));kf,kr=k;body=w['body'];old=body._state()
  def aba(event,scope,group):
   rep=KnowledgeBody.loads(body.owner.dumps());op=Write(packet(event,group,kf[5],kf[3],kr[5],pair.before,pair.after,(scope,kf[1],1)),None);pin=rep.write(op.packet,expected_prior=None).receipt;del rep
   self.assertEqual(body.write((op,Revoke(pin))).status,'source_and_memory_current')
  aba('unrelated','outside-'+w['tag'],'other-witness');self.assertEqual(body._state()[1:],old[1:]);self.assertEqual(s.check(),'current_rebound');self.assertFalse(s.retired)
  event=body.owner._active[pair.ref.source_ids[0]][1].event;old=body._state();aba(event,kf[0],'temporary-relevant-witness');self.assertEqual(body._state()[1:],old[1:]);self.assertEqual(read_pair(body,k)[0].ref,pair.ref);self.assertEqual(s.check(),'support_invalidated');self.assertEqual(s.check(),'support_invalidated')
 def test_actual_revoked_source_pair_not_geometry_prediction(self):
  w=build_pair_world(80418,'cal');_,k=w['spec'][0];pair,status=read_pair(w['body'],k);self.assertEqual(status,'observed');s=Support(w['body'],(pair.ref,));pin=w['body'].owner._active[pair.ref.source_ids[0]][0];self.assertEqual(w['body'].write((Revoke(_receipt(pin)),)).status,'source_and_memory_current');self.assertEqual(read_pair(w['body'],k)[1],'unqualified_source_pair');self.assertEqual(s.check(),'support_invalidated')
 def test_actual_measurement_no_type_leak_and_source_path_ambiguity(self):
  w=build_held(80421);a=CarrierAdapter(w,theta());bp=BridgePublic(FactorPublic(a));p=path_cue(w,(0,1));q=TransferCue(p,w['s1'],w['panel'][0]['measurement']);prep=prepare_transfer(bp,q);self.assertEqual(prep['status'],'current');self.assertEqual((prep['path_result']['status'],prep['path_result']['count']),('ambiguous_paths',2));self.assertEqual(len(prep['keys']),2);self.assertEqual(prep['measurement'].ref.keys[0][3],INPUT);fake=TransferCue(p,w['s1'],w['bridge_pairs'][0]);self.assertRaises(ValueError,lambda:prepare_transfer(bp,fake))
  severe=next(x for x in w['panel'] if x['variant']=='severe');sp=prepare_transfer(bp,TransferCue(path_cue(w,severe['pair']),w['s1'],severe['measurement']));m=sp['measurement'];res=residuals((predict(identity(),m.before),predict(identity(),m.before)),m.before,m.after);self.assertIsNone(res['costs'])
  self.assertEqual(w['body'].write(revoke_event(w,'bridge-exemplar-0')).status,'source_and_memory_current');self.assertEqual(bp.sync_after_external()['status'],'current');self.assertEqual(prepare_transfer(bp,q)['status'],'source_path_not_ambiguous')
 def test_exact_tie_not_proposal(self):
  keys=(('a',),('b',));res=dict(costs=(.0001,.0001));r=select(keys,res,dict(threshold=.01,margin=.012));self.assertEqual(r['status'],'ambiguous_transfer');self.assertIsNone(r['preferred'])
if __name__=='__main__':unittest.main()
