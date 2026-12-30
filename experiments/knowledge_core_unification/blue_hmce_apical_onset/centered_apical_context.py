"""G15b exact actual native token-code contrast, source-preserving bounded residual.
No target selection, owner, direct logit or external output.
"""
from __future__ import annotations
import contextlib,functools,math
import numpy as np
import torch
from onset_source import require,receipt,digest,source_cue,live_authority,hook
CAP=.08
MODES=('fallback','positive','centered','centered_deranged','centered_orthogonal')

def entropy_confidence(scores):
 a=scores.detach().double().flatten()
 if a.numel()<2 or not bool(torch.isfinite(a).all())or bool(torch.all(a==a[0])):return 0.
 p=torch.softmax(a,dim=0);h=float(-(p*p.clamp_min(1e-300).log()).sum());return max(0.,min(1.,1.-h/math.log(a.numel())))

def represented_angle(x,y):
 require(x.shape==y.shape==(64,)and x.dtype==y.dtype==torch.float32 and bool(torch.isfinite(x).all())and bool(torch.isfinite(y).all())and float(x.norm())>0 and float(y.norm())>0,'finite represented 64D angle')
 a=torch.nn.functional.normalize(x.detach().double(),dim=0);b=torch.nn.functional.normalize(y.detach().double(),dim=0);dot=torch.dot(a,b).clamp(-1.,1.);return math.atan2(float((b-dot*a).norm()),float(dot))

def actual_contrast(core,token_ids,scores,like,actual_stock,top_k=16):
 """Reconstruct exact native positive token-code context; contrast only after authority.
 Match native stable sort/filter/softmax and real get_vec64 returned bytes. No
 response-label index or externally supplied correct token in API.
 """
 require(isinstance(scores,torch.Tensor)and like.shape==actual_stock.shape==(64,)and like.dtype==actual_stock.dtype==torch.float32,'actual native score context contract')
 ids=[int(t)for t in token_ids];v=scores.detach().float().flatten();require(v.numel()==len(ids)and len(ids)>0,'actual native score ID order')
 finite=torch.isfinite(v);ii=torch.as_tensor(ids,dtype=torch.long,device=v.device)[finite];v=v[finite]
 if not v.numel()or (v.numel()>1 and bool(torch.all(v==v[0]))):
  require(torch.equal(actual_stock,torch.zeros_like(actual_stock)),'actual native flat score exact zero');return dict(status='exact_native_zero_fallback',stock=actual_stock,delta=torch.zeros_like(actual_stock),confidence=0.,norm=0.,ids=[],weights=None,codes=None)
 # Stable descending score then ascending native token ID is exactly native
 # top-k selection semantics, including tied cutoff. Reproduce accumulation order.
 by_id=torch.argsort(ii,stable=True);ordered=by_id[torch.argsort(v[by_id],descending=True,stable=True)][:min(max(1,top_k),v.numel())];sel=ii[ordered].tolist();vv=v[ordered].to(like.device);w=torch.softmax(vv,dim=0);codes=[];kept=[];actual_ids=[];raw_codes=[]
 for tid,weight in zip(sel,w):
  try:raw=core.get_vec64(int(tid)).detach().to(like).reshape(-1)
  except (IndexError,KeyError,RuntimeError,TypeError,ValueError):continue
  if raw.shape==like.shape and float(raw.norm())>0:
   require(bool(torch.isfinite(raw).all()),'actual native token code finite');raw_codes.append(raw);codes.append(torch.nn.functional.normalize(raw,p=2,dim=0));kept.append(weight);actual_ids.append(int(tid))
 if not codes:
  require(torch.equal(actual_stock,torch.zeros_like(actual_stock)),'actual native no-code zero');return dict(status='exact_native_no_code_fallback',stock=actual_stock,delta=torch.zeros_like(actual_stock),confidence=0.,norm=0.,ids=[],weights=None,codes=None)
 wt=torch.stack(kept);wt=wt/wt.sum().clamp_min(1e-12);U=torch.stack(codes,dim=0);mix=U.transpose(0,1)@wt;stock=torch.nn.functional.normalize(mix,p=2,dim=0)
 if not torch.equal(stock,actual_stock):return dict(status='native_positive_context_mismatch_refused',stock=actual_stock,delta=torch.zeros_like(actual_stock),confidence=0.,norm=0.,ids=actual_ids,weights=wt,codes=U,raw_codes=torch.stack(raw_codes),reconstructed=stock)
 contrast=U.detach().double().transpose(0,1)@(wt.detach().double()-1./len(wt));delta=contrast.to(like);n=float(delta.norm());status='qualified_centered_contrast'if n>1e-8 else 'degenerate_centered_contrast'
 return dict(status=status,stock=actual_stock,delta=delta,confidence=entropy_confidence(scores),norm=n,ids=actual_ids,weights=wt,codes=U,raw_codes=torch.stack(raw_codes),positive_unnormalized=mix)

class ContrastGate:
 def __init__(self,fit,cal):
  require(len(fit)>=4 and len(cal)>=4 and len({r['group']for r in fit})>=2 and len({r['group']for r in cal})>=2 and not{r['group']for r in fit}&{r['group']for r in cal},'independent source FIT/CAL groups')
  require(all(r['partition']=='fit'for r in fit)and all(r['partition']=='cal'for r in cal)and len({r['key']for r in fit+cal})==len(fit+cal),'no held calibration or duplicate source')
  n=[r['contrast']['norm']for r in fit if r['contrast']['status']=='qualified_centered_contrast'];require(len(n)>=3,'actual FIT positive contrast magnitude');self.scale=float(np.median(n));require(self.scale>1e-8,'nontrivial FIT contrast')
  cv=[self.small(r['contrast'])for r in cal];require(sum(x>0 for x in cv)>=3,'independent CAL nondegenerate contrast');self.fixed=float(np.mean(cv));self.summary=dict(fit_keys=[r['key']for r in fit],cal_keys=[r['key']for r in cal],fit_median_contrast_norm=self.scale,cal_alphas=cv,fixed_alpha=self.fixed,cap=CAP,scope='actual source-only contrast norm no answer/held')
 def small(self,c):return CAP*c['norm']/(c['norm']+self.scale)if c['status']=='qualified_centered_contrast'else 0.

def dose(source,contrast,gate,policy):
 if contrast['status']!='qualified_centered_contrast':return 0.
 if policy=='small_cal':require(gate is not None,'independent centered CAL gate');return gate.small(contrast)
 if policy=='small_fixed':require(gate is not None,'independent centered CAL gate');return gate.fixed
 if policy=='wave8_small':return min(CAP,contrast['confidence']*represented_angle(source,contrast['stock']))
 raise ValueError('unknown prospective bounded dose')

def context_residual(source,contrast,gate,policy,mode,donor=None):
 require(mode in MODES and source.shape==(64,) and source.dtype==torch.float32 and bool(torch.isfinite(source).all())and float(source.norm())>0,'actual source context mode')
 if mode=='fallback'or contrast['status']!='qualified_centered_contrast':return torch.zeros_like(source),dict(status='exact_source_fallback',angle=0.,nominal=0.,reason=contrast['status'])
 alpha=dose(source,contrast,gate,policy);require(0<=alpha<=CAP,'bounded frozen source angle');q=torch.nn.functional.normalize(source,dim=0)
 target=contrast['stock']if mode=='positive'else contrast['delta']
 if mode=='centered_deranged':
  if donor is None or donor['status']!='qualified_centered_contrast':return torch.zeros_like(source),dict(status='donor_unavailable_fallback',angle=0.,nominal=alpha)
  target=donor['delta']
 v=target.to(q);z=v-torch.dot(v,q)*q
 if float(z.norm())<1e-8 or alpha<=0:return torch.zeros_like(source),dict(status='degenerate_tangent_fallback',angle=0.,nominal=alpha)
 t=torch.nn.functional.normalize(z,dim=0)
 if mode=='centered_orthogonal':
  qd=q.double();td=t.double();candidate=None
  for i in torch.argsort(torch.abs(qd),stable=True).tolist():
   x=torch.zeros_like(qd);x[i]=1.;x=x-torch.dot(x,qd)*qd-torch.dot(x,td)*td;n=float(x.norm())
   if n>1e-8:candidate=(x/n).float();break
  if candidate is None:return torch.zeros_like(source),dict(status='orthogonal_unavailable_fallback',angle=0.,nominal=alpha)
  t=candidate
 y=math.cos(alpha)*q+math.sin(alpha)*t;actual=represented_angle(q,y);require(abs(float(y.norm())-1)<2e-6 and abs(actual-alpha)<2e-6,'actual represented matched source angle/norm');return y,dict(status='source_preserving_'+mode,angle=actual,nominal=alpha,norm=float(y.norm()))

class CenteredTransportScope:
 """Prospective actual score-context seam; no owner created or mutated weights.
 Nest inside witnessed G10b OnsetScope (same authority as G14)."""
 def __init__(self,core,gate,provenance,onset,s,mode,policy,confidence,donor,emit):
  self.core=core;self.gate=gate;self.prov=provenance;self.onset=onset;self.s=s;self.mode=mode;self.policy=policy;self.confidence=confidence;self.donor=donor;self.emit=emit;self.pos=None;self.change=None;self.fused=None
 def log(self,stage,**r):self.emit(dict(stage=stage,source=self.s.source_id,mode=self.mode,policy=self.policy,**r))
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
   cc=actual_contrast(c,tokens,scores,like,stock);donor=None if self.donor is None else self.donor['contrast'];y,info=context_residual(src,cc,self.confidence,self.policy,self.mode,donor)
   require(self.change is None,'one actual onset score-context intervention');self.change=dict(row=row,context_sha=digest(y),returned_norm=float(y.norm()))
   packed={k:receipt(v)if isinstance(v,torch.Tensor)else v for k,v in cc.items()}
   self.log('g15b_context_return',row=row,key=repr(k),actual_scores=receipt(scores.detach().float()),source_cue=receipt(src),stock_context=receipt(stock),returned_context=receipt(y),contrast=packed,donor_source=None if self.donor is None else self.donor['source'],donor_delta=None if donor is None else receipt(donor['delta']),**info)
   return y
  @functools.wraps(old_transmit)
  def transmit(x,*a,**kw):
   y=old_transmit(x,*a,**kw)
   if self.pos==0 and self.change is not None:
    require(self.fused is None,'one actual fused onset transport');self.fused=dict(input_sha=digest(x),output_sha=digest(y));self.log('g15b_fused_transport',actual_fused_input=receipt(x),actual_transmitted=receipt(y))
   return y
  @functools.wraps(old_components)
  def components(q,prefix,pos,*a,**kw):
   require(self.pos is None,'no nested native component scope');self.pos=int(pos);self.change=None;self.fused=None
   try:
    result=old_components(q,prefix,pos,*a,**kw)
    if pos==0 and self.change is not None:
     require(self.fused is not None,'actual fused context consumed');d=c._last_mesh_context;res=float(d['ca3_resonance']);actual=float(d['ca3_norm']);expected=(self.change['returned_norm'] if self.change['returned_norm']>0 else 1.)*res;require(abs(actual-expected)<3e-6,'actual native CA3 fused norm matches seam/fallback')
     require(d['ca3_pole_idx']==self.change['row']and d['ca3_trace_status']=='unique','actual context row authority');out=result[1];self.log('g15b_actual_native_onset',actual_ca3_norm=actual,actual_resonance=res,actual_swr_status=d['ca3_swr_status'],actual_score_span=float(d['ca3_swr_score_span']),fused=self.fused,presented=receipt(out.presented_input),row=self.change['row'],returned_context_sha=self.change['context_sha'])
    elif pos>0:self.log('g15b_continuation_native',pos=int(pos),modified=False)
    else:self.log('g15b_onset_refused',reason='no actual G10b witnessed source-score context chain')
    return result
   finally:self.pos=None;self.change=None;self.fused=None
  with contextlib.ExitStack()as stack:
   for o,n,f in ((c,'_language_score_context',context),(c,'_transmit_temporal_vector',transmit),(c,'_language_token_components',components)):stack.enter_context(hook(o,n,f))
   yield self
