import math,unittest,torch
from test_shared_reused import fixture,event,candidate_callback
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.organism.trainer_handoff import data_sha256
from live_phase_credit import LiveScope
from phase_error import contrast,EOS
class Phase(unittest.TestCase):
 def test_isolated_direction(self):
  e=torch.tensor([.999,-.001,-.998],dtype=torch.float32)
  y,r=contrast(e,0,1,'ONSET')
  self.assertTrue(r['modified']);self.assertGreater(r['contrast_ratio'],1.);self.assertAlmostEqual(float(y.norm()),float(e.norm()),places=6)
  y,r=contrast(e,1,1,'STOP');self.assertIs(y,e);self.assertFalse(r['modified'])
  y,r=contrast(e,0,1,'CONTINUE');self.assertIs(y,e)
  with self.assertRaises(ValueError):contrast(e,1,1,'ONSET')
 def test_actual_native_onset_component(self):
  d={}
  for arm in ('stock','slack_compensated','phase_slack'):
   m,_,_=fixture();l=SpikingLanguageLoop(m,seed=20,learning_rate=.1);l.ensure_tokens([0,1,EOS]);Q=torch.ones((l.d_features,1),dtype=torch.float64)/math.sqrt(l.d_features);W=l.w_projector.clone();out=event(m);records=[];kw={}
   if arm!='stock':
    X=Q.T.float();score=(X@W).double();targets=score.argmax(1);floor=.5*(score[torch.arange(1),targets,None]-score);kw=dict(X=X,targets=targets,floor=floor)
   with LiveScope(l,Q,arm,records.append,**kw) as s:
    with s.teacher(out,0,0,'native-component',1.):
     with self.assertRaises(RuntimeError):candidate_callback(s,l)
     z=l.learn(out,0,[0,1,EOS],1.);s.result(z)
   self.assertEqual(len(records),1);r=records[0];self.assertTrue(r['scored'])
   if arm=='phase_slack':
    self.assertTrue(r['phase_error']['modified']);self.assertNotEqual(r['phase_error']['original_error_sha'],r['phase_error']['candidate_error_sha']);self.assertGreaterEqual(r['old_reference_margin_after'],-2e-5);self.assertAlmostEqual(r['phase_error']['native_norm'],r['phase_error']['candidate_norm'],places=6)
   d[arm]=(data_sha256(m.export_state_dict()),data_sha256((l.mesh_vector_encoder,l.temporal_encoder)),r)
  self.assertEqual(len({x[:2]for x in d.values()}),1)
  print('actual physical phase credit',d['phase_slack'][2]['phase_error'])
if __name__=='__main__':unittest.main(verbosity=2)
