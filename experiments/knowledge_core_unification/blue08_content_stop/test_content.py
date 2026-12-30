import math,unittest,torch
from test_shared_reused import fixture,event,candidate_callback
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.organism.trainer_handoff import data_sha256
from live_content_credit import LiveScope
from phase_error import EOS
from content_dose import ContentLedger
def reference():
 r=[]
 for i in range(96):
  content=i%2;lesson=f'lesson{i}'
  r.extend([dict(lesson_id=lesson,position=0,target=content,role='ONSET',applied_native_norm=.02,content=content),dict(lesson_id=lesson,position=1,target=EOS,role='STOP',applied_native_norm=.01 if content==0 else .03,content=content)])
 return r
class Content(unittest.TestCase):
 def test_groups_and_causal_order(self):
  r=reference();d=ContentLedger(r,True)
  d.settle(r[0],.02);d.settle(r[1],0.)
  d.settle(r[2],.01);self.assertAlmostEqual(d.offer(r[3]),.03)
  d.settle(r[3],.03);d.settle(r[4],0.)
  self.assertAlmostEqual(d.offer(r[5]),.02)
  self.assertEqual(d.content(r[5]),0)
 def test_actual_stop(self):
  results=[]
  for arm in ('content_capped','content_stop_contrast'):
   m,_,_=fixture();l=SpikingLanguageLoop(m,seed=20,learning_rate=.1);l.ensure_tokens([0,1,EOS]);Q=torch.ones((l.d_features,1),dtype=torch.float64)/math.sqrt(l.d_features);W=l.w_projector.clone();records=[]
   X=Q.T.float();score=(X@W).double();targets=score.argmax(1);floor=.5*(score[torch.arange(1),targets,None]-score)
   d=ContentLedger(reference(),True);d.settle(reference()[0],0.)
   with LiveScope(l,Q,arm,records.append,X=X,targets=targets,floor=floor,budget=d) as s:
    out=event(m);out.language_onset=False
    with s.teacher(out,EOS,1,'lesson0',1.):
     with self.assertRaises(RuntimeError):candidate_callback(s,l)
     z=l.learn(out,EOS,[0,1,EOS],1.);s.result(z)
   self.assertEqual(len(records),1);r=records[0];self.assertTrue(r['scored']);self.assertLessEqual(r['applied_native_norm'],.01+2e-5);self.assertEqual(r['dose']['content'],0)
   self.assertEqual(r['phase_error']['modified'],arm=='content_stop_contrast')
   if arm=='content_stop_contrast':self.assertEqual(r['phase_error']['comparison_token'],0);self.assertGreaterEqual(r['phase_error']['contrast_ratio'],1.-2e-6)
   results.append((data_sha256(m.export_state_dict()),data_sha256((l.mesh_vector_encoder,l.temporal_encoder))))
   print(arm,'actual STOP applied',r['applied_native_norm'],'contrast',r['phase_error']['contrast_ratio'])
  self.assertEqual(len(set(results)),1)
if __name__=='__main__':unittest.main(verbosity=2)
