import unittest,threading,torch
from live_credit import LiveScope
from test_shared_reused import fixture,event,candidate_callback
from ziwago.organism.trainer_handoff import data_sha256
class Extended(unittest.TestCase):
 def test_actual_single_physical_component_new_arms(self):
  d={}
  for arm in ('stock','compensated','onset_compensated','slack_compensated'):
   m,l,Q=fixture();W=l.w_projector.clone();records=[];kw={}
   if arm=='slack_compensated':
    X=Q.T.float();score=(X@W).double();targets=score.argmax(1);floor=.5*(score[torch.arange(1),targets,None]-score)
    kw=dict(X=X,targets=targets,floor=floor)
   with LiveScope(l,Q,arm,records.append,**kw) as s:
    o=event(m)
    with s.teacher(o,0,0,'native-component',1.):
     with self.assertRaises(RuntimeError):candidate_callback(s,l)
     err=[]
     def other():
      try:candidate_callback(s,l)
      except RuntimeError as e:err.append(str(e))
     th=threading.Thread(target=other);th.start();th.join()
     self.assertEqual(len(err),1);self.assertTrue(torch.equal(W,l.w_projector))
     z=l.learn(o,0,[0,1,2],1.);s.result(z)
   self.assertEqual(len(records),1);r=records[0];self.assertTrue(r['scored']);self.assertLessEqual(r['update_read_norm'],1.000001*r['read_norm'])
   if arm=='slack_compensated':self.assertGreaterEqual(r['old_reference_margin_after'],-2e-5)
   d[arm]=(data_sha256(m.export_state_dict()),data_sha256((l.mesh_vector_encoder,l.temporal_encoder)),r['applied_native_norm'])
  self.assertEqual(len({x[:2]for x in d.values()}),1)
  print('actual physical component extended native norms',d)
 def test_immutable_reference_and_failed_entry(self):
  m,l,Q=fixture();X=Q.T.float();sc=(X@l.w_projector).double();t=sc.argmax(1);floor=.5*(sc[torch.arange(1),t,None]-sc)
  s=LiveScope(l,Q,'slack_compensated',lambda r:None,X=X,targets=t,floor=floor);X.zero_()
  with s:
   o=event(m)
   s.ref[0].zero_()
   with self.assertRaisesRegex(RuntimeError,'changed immutable'): 
    with s.teacher(o,0,0,'bad-ref',1.):pass
  self.assertNotIn('_learn_token',vars(l))
if __name__=='__main__':unittest.main(verbosity=2)
