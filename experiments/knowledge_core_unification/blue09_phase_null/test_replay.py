import math,unittest,torch
from test_shared_reused import fixture,event,candidate_callback
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.organism.trainer_handoff import data_sha256
from live_stop_replay import LiveScope
from phase_error import EOS
class Replay(unittest.TestCase):
 def test_actual_stop_physical(self):
  states=[];rows={}
  for arm in ('replay_none','replay_sham','replay_null'):
   m,_,_=fixture();l=SpikingLanguageLoop(m,seed=20,learning_rate=.1);l.ensure_tokens([0,1,EOS]);Q=torch.ones((l.d_features,1),dtype=torch.float64)/math.sqrt(l.d_features);W=l.w_projector.clone();out=event(m);out.language_onset=False;records=[]
   X=Q.T.float();score=(X@W).double();targets=score.argmax(1);floor=.5*(score[torch.arange(1),targets,None]-score)
   with LiveScope(l,Q,arm,records.append,X=X,targets=targets,floor=floor)as s:
    with s.teacher(out,EOS,1,'real-stop',1.):
     with self.assertRaises(RuntimeError):candidate_callback(s,l)
     z=l.learn(out,EOS,[0,1,EOS],1.);s.result(z)
   q=records[0];self.assertTrue(q['scored']);self.assertGreaterEqual(q['old_reference_margin_after'],-2e-5);rows[arm]=q
   state=(data_sha256(m.export_state_dict()),data_sha256((l.mesh_vector_encoder,l.temporal_encoder)));states.append(state)
   print(arm,'actual',q['applied_native_norm'],'null component',q['protected_component_norm'])
   if arm=='replay_none':self.assertTrue(torch.equal(l.w_projector,W))
   else:
    off=[i for i in range(3)if i!=l.token_to_col[EOS]];self.assertTrue(torch.equal(l.w_projector[:,off],W[:,off]))
    self.assertLessEqual(q['error_norm'],q['original_error_norm']*(1+1e-6))
  self.assertEqual(len(set(states)),1)
  self.assertLess(rows['replay_null']['protected_component_norm'],1e-5)
  self.assertGreater(rows['replay_null']['applied_native_norm'],0.)
if __name__=='__main__':unittest.main(verbosity=2)
