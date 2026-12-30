import unittest,types
import numpy as np,torch
from onset_context_amplitude import MagnitudeGate,magnitude,transform,ContextTransportScope,CAP
from onset_source import source_cue,source_key,digest
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from source_panel import Source
import crossed_panel as cross
class ScoreFixture:
 _language_score_context=Flat._language_score_context
 def get_vec64(self,t):return torch.eye(64)[int(t)%64]
class Tests(unittest.TestCase):
 def gate(self):
  z=[]
  for p,groups in [('fit',(0,1)),('cal',(2,3))]:
   for g in groups:
    for i in (0,1):z.append(dict(key=f'{g}-{i}',partition=p,group=g,scores=torch.tensor([.1*(i+1),-.2,.3])))
  return MagnitudeGate(z[:4],z[4:])
 def test_exact_native_flatness_discontinuity(self):
  f=ScoreFixture();like=torch.eye(64)[0];ids=[1,2,3]
  self.assertTrue(torch.equal(f._language_score_context(ids,torch.zeros(3),like),torch.zeros_like(like)))
  for a in (1e-8,1e-4,.1,1.):
   y=f._language_score_context(ids,torch.tensor([a,0.,0.]),like);self.assertAlmostEqual(float(y.norm()),1.,places=6)
 def test_flat_zero_and_pure(self):
  f=ScoreFixture();q=torch.eye(64)[0];s=torch.tensor([.01,0.,0.]);y=f._language_score_context([1,2,3],s,q);gate=self.gate()
  for m in ('stock_normalized','fallback','pure_cal','pure_fixed','residual_cal','residual_fixed','residual_deranged'):
   zero=torch.zeros_like(q);z,rec=transform(q,zero,torch.zeros(3),gate,m,torch.eye(64)[4]);self.assertIs(z,zero)
  for m in ('pure_cal','pure_fixed'):
   z,rec=transform(q,y,s,gate,m);self.assertAlmostEqual(float(z.norm()),rec['alpha'],places=6);self.assertTrue(torch.allclose(z/y.norm(),y*rec['alpha']))
 def test_residual_matched_angle_and_norm(self):
  q=torch.eye(64)[0];f=ScoreFixture();s=torch.tensor([.3,0.,0.]);y=f._language_score_context([1,2,3],s,q);gate=self.gate();d=torch.eye(64)[4];a,ra=transform(q,y,s,gate,'residual_cal');b,rb=transform(q,y,s,gate,'residual_deranged',d);self.assertAlmostEqual(ra['angle'],rb['angle'],places=6);self.assertAlmostEqual(float(a.norm()),1.,places=6);self.assertAlmostEqual(float(b.norm()),1.,places=6);self.assertFalse(torch.equal(a,b));self.assertLessEqual(ra['alpha'],CAP)
 def test_calibration_reject_held(self):
  x=[dict(key=str(i),partition='held',group=i//2,scores=torch.tensor([1.,0.]))for i in range(8)]
  with self.assertRaises(RuntimeError):MagnitudeGate(x[:4],x[4:])
 def test_actual_native_context_function_seam_fixture(self):
  raw=cross.source(0,(0,0,0,0,0,0,0),'B').raw;s=Source('fixture',0,raw,'train','B',0);base=torch.eye(64)[0]
  ro=types.SimpleNamespace(w_ca3_attractors=base[None],col_to_tok=[1,2,3],tok_to_col={1:0,2:1,3:2},episode_trace_status=lambda row:'unique',episode_trace=lambda row:[1,2]);g=types.SimpleNamespace(ro=ro,rows=[{source_key(s)}]);p=types.SimpleNamespace(active_token=True,valid=lambda:0);o=types.SimpleNamespace(context_pending=None);scores=torch.tensor([.3,.1,-.2]);gate=self.gate();logs=[]
  class F(ScoreFixture):
   def __init__(self):self.dendritic_plateau_readout=ro
   def _language_score_context(self,ids,sc,like):
    z=Flat._language_score_context(self,ids,sc,like)
    if o.context_pending is not None:o.context_pending=None
    return z
   def _transmit_temporal_vector(self,v):return v.clone()
   def _language_token_components(self,q,prefix,pos):
    if pos==0:o.context_pending=(0,digest(scores))
    y=self._language_score_context([1,2,3],scores,q);norm=float(y.norm());r=.8;ctx=(y if norm else source_cue(s.raw,base,'typed'))*r;v=self._transmit_temporal_vector(torch.nn.functional.normalize(q+ctx,dim=0));self._last_mesh_context=dict(ca3_resonance=r,ca3_norm=float(ctx.norm()),ca3_pole_idx=0,ca3_trace_status='unique',ca3_swr_status='learned_swr_context'if norm else 'trace_fallback_no_discriminative_scores',ca3_swr_score_span=.5);return None,types.SimpleNamespace(presented_input=v)
  c=F();q=torch.eye(64)[5]
  with ContextTransportScope(c,g,p,o,s,'pure_cal',gate,None,logs.append).scope():c._language_token_components(q,[],0);c._language_token_components(q,[1],1)
  self.assertEqual([x['stage']for x in logs],['g14_context_return','g14_fused_transport','g14_actual_native_onset','g14_continuation_native']);self.assertAlmostEqual(logs[2]['actual_ca3_norm'],gate.alpha(scores)*.8,places=6);self.assertFalse(logs[-1]['modified'])
if __name__=='__main__':unittest.main()
