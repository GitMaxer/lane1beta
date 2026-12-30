"""G14 bounded native apical score-context seam; source-only confidence, no output target."""
from __future__ import annotations
import contextlib,functools,math
import numpy as np
import torch
from onset_source import require,sha,canon,digest,receipt,source_cue,live_authority,hook
CAP=.35
MODES=('stock_normalized','fallback','pure_cal','pure_fixed','residual_cal','residual_fixed','residual_deranged')
def magnitude(scores):
 a=scores.detach().float().reshape(-1);require(a.numel()>1 and bool(torch.isfinite(a).all()),'actual finite score vector');return float((a-a.mean()).square().mean().sqrt())
def flat(scores):return bool(torch.all(scores==scores.flatten()[0]))
class MagnitudeGate:
 def __init__(self,fit,cal):
  # Entries only source identity/group/actual score vector, no answer IDs.
  require(len(fit)>=4 and len(cal)>=4 and len({r['group']for r in fit})>=2 and len({r['group']for r in cal})>=2 and not{r['group']for r in fit}&{r['group']for r in cal},'independent FIT/CAL source groups')
  require(all(r['partition']=='fit'for r in fit)and all(r['partition']=='cal'for r in cal),'held gate fit forbidden');require(len({r['key']for r in fit+cal})==len(fit+cal),'distinct source keys')
  vals=[magnitude(r['scores'])for r in fit if not flat(r['scores'])];require(len(vals)>=3,'positive FIT native scores');self.scale=float(np.median(vals));require(self.scale>1e-8,'nontrivial FIT score magnitude')
  cv=[self.alpha(r['scores'])for r in cal];require(sum(v>0 for v in cv)>=3,'independent positive CAL evidence');self.fixed=float(np.mean(cv));require(0<self.fixed<=CAP,'frozen CAL equal amplitude')
  self.summary=dict(fit_keys=[r['key']for r in fit],cal_keys=[r['key']for r in cal],fit_median_rms=self.scale,cal_alphas=cv,fixed_alpha=self.fixed,cap=CAP,score_metric='centered_rms_no_target',selection='source magnitude only no correctness/held')
 def alpha(self,scores):
  if flat(scores):return 0.
  c=magnitude(scores);return CAP*c/(c+self.scale)

def transform(source,normal,scores,gate,mode,donor=None):
 require(mode in MODES and source.shape==normal.shape==(64,)and source.dtype==normal.dtype==torch.float32 and bool(torch.isfinite(source).all())and bool(torch.isfinite(normal).all()),'native score-context/source cue contract')
 if flat(scores) or float(normal.norm())==0.:
  # Native produces zero exactly for tied scores; never introduce a residual.
  require(float(normal.norm())==0.,'flat native must be exact zero');return normal,dict(status='native_zero_fallback',alpha=0.,angle=None,norm=0.)
 if mode=='stock_normalized':return normal,dict(status='stock',alpha=1.,angle=None,norm=float(normal.norm()))
 if mode=='fallback':return torch.zeros_like(normal),dict(status='explicit_source_fallback',alpha=0.,angle=None,norm=0.)
 require(gate is not None,'source confidence gate unavailable');alpha=gate.fixed if mode.endswith('fixed')else gate.alpha(scores);require(0<alpha<=CAP,'bounded frozen confidence')
 if mode.startswith('pure'):
  y=normal*alpha;return y,dict(status='pure_replacement',alpha=alpha,angle=None,norm=float(y.norm()))
 q=torch.nn.functional.normalize(source,dim=0);v=normal if mode!='residual_deranged'else donor
 if v is None or v.shape!=normal.shape or not bool(torch.isfinite(v).all()) or float(v.norm())<1e-9:return torch.zeros_like(normal),dict(status='abstain_residual_donor',alpha=alpha,angle=None,norm=0.)
 z=v-torch.dot(v,q)*q
 if float(z.norm())<1e-8:return torch.zeros_like(normal),dict(status='abstain_degenerate_tangent',alpha=alpha,angle=None,norm=0.)
 y=math.cos(alpha)*q+math.sin(alpha)*torch.nn.functional.normalize(z,dim=0);actual=float(torch.acos(torch.dot(torch.nn.functional.normalize(y,dim=0),q).clamp(-1,1)));require(abs(float(y.norm())-1)<2e-6 and abs(actual-alpha)<2e-6,'same source residual norm/angle')
 return y,dict(status='source_preserving_residual',alpha=alpha,angle=actual,norm=float(y.norm()))

class ContextTransportScope:
 """Nest inside G10b OnsetScope (so old ctx captures native original),
 outside cap observer. Actual source/score authority at pos0 only.
 """
 def __init__(self,core,gate,provenance,onset,s,mode,confidence,donor,emit):
  self.core=core;self.gate=gate;self.prov=provenance;self.onset=onset;self.s=s;self.mode=mode;self.confidence=confidence;self.donor=donor;self.emit=emit;self.pos=None;self.change=None;self.fused=None
 def log(self,stage,**r):self.emit(dict(stage=stage,source=self.s.source_id,mode=self.mode,**r))
 @contextlib.contextmanager
 def scope(self):
  c=self.core;old_ctx=c._language_score_context;old_components=c._language_token_components;old_transmit=c._transmit_temporal_vector
  @functools.wraps(old_ctx)
  def context(tokens,scores,like,*a,**kw):
   pending=self.onset.context_pending;matched=(self.pos==0 and pending is not None and isinstance(scores,torch.Tensor)and list(tokens)==list(c.dendritic_plateau_readout.col_to_tok)and digest(scores.detach().float())==pending[1])
   stock=old_ctx(tokens,scores,like,*a,**kw)
   if not matched:return stock
   row=pending[0];require(self.prov.active_token and self.prov.valid()==row and self.onset.context_pending is None,'actual unique onset source score consumed')
   k,trace,base=live_authority(c.dendritic_plateau_readout,self.gate,self.s,row);src=source_cue(self.s.raw,base,'typed').to(stock)
   d=None if self.donor is None else self.donor['context'].to(stock);y,info=transform(src,stock,scores,self.confidence,self.mode,d)
   require(self.change is None,'one actual onset score-context intervention');self.change=dict(row=row,context_sha=digest(y),stock_sha=digest(stock),source_sha=digest(src),returned_norm=float(y.norm()),status=info['status'])
   self.log('g14_context_return',row=row,key=repr(k),actual_scores=receipt(scores.detach().float()),source_cue=receipt(src),stock_context=receipt(stock),returned_context=receipt(y),donor_source=None if self.donor is None else self.donor['source'],donor_context=None if d is None else receipt(d),**info)
   return y
  @functools.wraps(old_transmit)
  def transmit(x,*a,**kw):
   y=old_transmit(x,*a,**kw)
   if self.pos==0 and self.change is not None:
    require(self.fused is None,'one actual fused onset transport');self.fused=dict(input_sha=digest(x),output_sha=digest(y));self.log('g14_fused_transport',actual_fused_input=receipt(x),actual_transmitted=receipt(y))
   return y
  @functools.wraps(old_components)
  def components(q,prefix,pos,*a,**kw):
   require(self.pos is None,'no nested native component scope');self.pos=int(pos);self.change=None;self.fused=None
   try:
    result=old_components(q,prefix,pos,*a,**kw)
    if pos==0 and self.change is not None:
     require(self.fused is not None,'actual fused context consumed');d=c._last_mesh_context;res=float(d['ca3_resonance']);actual=float(d['ca3_norm']);expected=(self.change['returned_norm'] if self.change['returned_norm']>0 else 1.)*res;require(abs(actual-expected)<3e-6,'actual native CA3 fused norm matches seam/fallback')
     require(d['ca3_pole_idx']==self.change['row']and d['ca3_trace_status']=='unique','actual context row authority');out=result[1];self.log('g14_actual_native_onset',actual_ca3_norm=actual,actual_resonance=res,actual_swr_status=d['ca3_swr_status'],actual_score_span=float(d['ca3_swr_score_span']),fused=self.fused,presented=receipt(out.presented_input),row=self.change['row'],returned_context_sha=self.change['context_sha'])
    elif pos>0:self.log('g14_continuation_native',pos=int(pos),modified=False)
    else:self.log('g14_onset_refused',reason='no actual G10b witnessed source-score context chain')
    return result
   finally:self.pos=None;self.change=None;self.fused=None
  with contextlib.ExitStack()as stack:
   for o,n,f in ((c,'_language_score_context',context),(c,'_transmit_temporal_vector',transmit),(c,'_language_token_components',components)):stack.enter_context(hook(o,n,f))
   yield self
