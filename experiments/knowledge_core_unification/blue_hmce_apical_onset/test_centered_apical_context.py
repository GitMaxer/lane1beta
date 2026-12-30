import unittest,types
import torch
from centered_apical_context import ContrastGate,actual_contrast,context_residual,represented_angle,CenteredTransportScope,CAP
from test_onset_context_amplitude import ScoreFixture,Flat,Source,cross,source_cue,source_key,digest
class Tests(unittest.TestCase):
 def create(self,scores,ids=None,fixture=None,q=None):
  f=fixture or ScoreFixture();q=torch.eye(64)[0] if q is None else q;ids=ids or list(range(1,len(scores)+1));stock=f._language_score_context(ids,scores,q);return actual_contrast(f,ids,scores,q,stock)
 def gate(self):
  s=[]
  for p,groups in [('fit',(0,1)),('cal',(2,3))]:
   for g in groups:
    for i in (0,1):s.append(dict(key=f'{g}-{i}',partition=p,group=g,contrast=self.create(torch.tensor([.1*(i+1),-.2,.3]))))
  return ContrastGate(s[:4],s[4:])
 def test_exact_native_flat_and_tiny(self):
  q=torch.eye(64)[0];g=self.gate();flat=self.create(torch.zeros(3));self.assertEqual(flat['status'],'exact_native_zero_fallback')
  for m in ['positive','centered','centered_deranged','centered_orthogonal','fallback']:
   y,info=context_residual(q,flat,g,'small_cal',m);self.assertTrue(torch.equal(y,torch.zeros_like(q)))
  for a in (1e-8,1e-4,.1,1.):
   c=self.create(torch.tensor([a,0.,0.]));self.assertAlmostEqual(float(c['stock'].norm()),1.,places=6);self.assertLess(c['norm'],1.)
  self.assertLess(self.create(torch.tensor([1e-4,0.,0.]))['norm'],.001)
 def test_native_tie_cutoff_invalid_and_offset(self):
  class F(ScoreFixture):
   def get_vec64(self,t):
    if int(t)==2:raise ValueError('missing')
    if int(t)==3:return torch.zeros(64)
    return super().get_vec64(t)
  ids=list(reversed(range(1,21)));s=torch.tensor([1.]+[0.]*18+[float('nan')]);c=self.create(s,ids,F());self.assertEqual(c['status'],'qualified_centered_contrast');self.assertEqual(c['ids'][0],20);self.assertEqual(c['ids'][1:],list(range(4,17)));self.assertTrue(torch.allclose(c['delta'],c['codes'].T@(c['weights']-1./len(c['weights'])),atol=1e-7))
  d=self.create(s+4.,ids,F());self.assertTrue(torch.equal(c['delta'],d['delta']))
 def test_exact_reconstruction_refusal(self):
  f=ScoreFixture();q=torch.eye(64)[0];s=torch.tensor([.3,.1,-.2]);c=actual_contrast(f,[1,2,3],s,q,q);self.assertEqual(c['status'],'native_positive_context_mismatch_refused');self.assertEqual(c['norm'],0.)
 def test_matched_source_angle_norm(self):
  q=torch.eye(64)[0];c=self.create(torch.tensor([.3,.1,-.2]));d=self.create(torch.tensor([-.2,.3,.1]),[4,5,6]);g=self.gate()
  for p in ['small_cal','small_fixed','wave8_small']:
   ys=[context_residual(q,c,g,p,m,d)for m in ['positive','centered','centered_deranged','centered_orthogonal']];angles=[represented_angle(q,y)for y,r in ys];self.assertLess(max(angles)-min(angles),2e-6);self.assertLessEqual(max(angles),CAP+2e-6)
   self.assertTrue(all(abs(float(y.norm())-1.)<2e-6 for y,_ in ys));self.assertFalse(torch.equal(ys[1][0],ys[2][0]));self.assertFalse(torch.equal(ys[1][0],ys[3][0]))
  y,r=context_residual(q,c,g,'small_cal','centered_deranged');self.assertEqual(r['status'],'donor_unavailable_fallback');self.assertTrue(torch.equal(y,torch.zeros_like(q)))
 def test_hold_refuse(self):
  z=[dict(key=str(i),partition='held',group=i//2,contrast=self.create(torch.tensor([1.,0.])))for i in range(8)]
  with self.assertRaises(RuntimeError):ContrastGate(z[:4],z[4:])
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
  with CenteredTransportScope(c,g,p,o,s,'centered','small_cal',gate,None,logs.append).scope():c._language_token_components(q,[],0);c._language_token_components(q,[1],1)
  self.assertEqual([x['stage']for x in logs],['g15b_context_return','g15b_fused_transport','g15b_actual_native_onset','g15b_continuation_native']);self.assertAlmostEqual(logs[2]['actual_ca3_norm'],.8,places=6);self.assertFalse(logs[-1]['modified'])
if __name__=='__main__':unittest.main()
