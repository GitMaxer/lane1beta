import math,unittest,torch
from test_shared_reused import fixture,event,candidate_callback
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.organism.trainer_handoff import data_sha256
from live_dose_credit import LiveScope
from phase_error import EOS
from dose import DoseLedger
def reference(cap):
 return [dict(lesson_id='native-component',position=0,target=0,role='ONSET',applied_native_norm=cap)]+[dict(lesson_id=f'r{i}',position=1,target=EOS,role='STOP',applied_native_norm=.1)for i in range(191)]
class Dose(unittest.TestCase):
 def test_prefix(self):
  r=reference(.01);d=DoseLedger(r)
  with self.assertRaises(RuntimeError):d.offer(r[1])
  self.assertAlmostEqual(d.offer(r[0]),.01)
  d.settle(r[0],0)
  d.settle(r[1],0)
  self.assertAlmostEqual(d.offer(r[2]),.2)
  with self.assertRaises(RuntimeError):d.settle(r[2],.3)
 def test_actual_native_component(self):
  results=[]
  for cap in (.01,0.):
   m,_,_=fixture();l=SpikingLanguageLoop(m,seed=20,learning_rate=.1);l.ensure_tokens([0,1,EOS]);Q=torch.ones((l.d_features,1),dtype=torch.float64)/math.sqrt(l.d_features);W=l.w_projector.clone();out=event(m);records=[]
   X=Q.T.float();score=(X@W).double();targets=score.argmax(1);floor=.5*(score[torch.arange(1),targets,None]-score)
   with LiveScope(l,Q,'phase_capped',records.append,X=X,targets=targets,floor=floor,budget=DoseLedger(reference(cap))) as s:
    with s.teacher(out,0,0,'native-component',1.):
     with self.assertRaises(RuntimeError):candidate_callback(s,l)
     z=l.learn(out,0,[0,1,EOS],1.);s.result(z)
   r=records[0];self.assertTrue(r['scored']);self.assertLessEqual(r['applied_native_norm'],cap+2e-5);self.assertLessEqual(r['dose_scale'],1.);self.assertGreaterEqual(r['old_reference_margin_after'],-2e-5)
   if cap==0:self.assertTrue(torch.equal(l.w_projector,W));self.assertEqual(r['applied_native_norm'],0)
   results.append((data_sha256(m.export_state_dict()),data_sha256((l.mesh_vector_encoder,l.temporal_encoder))))
   print('actual native cap',cap,'applied',r['applied_native_norm'])
  self.assertEqual(len(set(results)),1)
if __name__=='__main__':unittest.main(verbosity=2)
