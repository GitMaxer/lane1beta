"""Actual source-clause witness; opt-in decoder aggregation experiment only."""
from __future__ import annotations
import contextlib,functools,hashlib,math,re,threading
import numpy as np
import torch
PATTERN=re.compile(rb'For [A-Z][a-z]{1,15} ref R[0-9]{2}, state the badge color\.')
def require(v,m):
 if not v:raise RuntimeError(m)
def sha(q):return hashlib.sha256(q.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
@contextlib.contextmanager
def hook(obj,name,fn):
 had=name in vars(obj);old=vars(obj).get(name);setattr(obj,name,fn)
 try:yield
 finally:
  require(vars(obj).get(name)is fn,'foreign owner source hook')
  if had:setattr(obj,name,old)
  else:delattr(obj,name)
def pair(base,content,mode):
 """Stock-to-content native angle, matched orthogonal tangent sham."""
 if mode=='stock':return base,None
 require(mode in ('content','sham')and base.shape==content.shape==(64,)and base.dtype==content.dtype==torch.float32 and bool(torch.isfinite(base).all())and bool(torch.isfinite(content).all()),'actual native q boundary')
 b=torch.nn.functional.normalize(base,dim=0);c=torch.nn.functional.normalize(content,dim=0);co=float((b*c).sum().clamp(-1,1));t=c-co*b;tn=float(t.norm())
 if tn<1e-6:return base,None
 if mode=='content':out=c
 else:
  u=t/tn;z=u.roll(23);z=z-(z*b).sum()*b-(z*u).sum()*u;zn=float(z.norm())
  if zn<1e-6:return base,None
  out=torch.nn.functional.normalize(co*b+tn*z/zn,dim=0)
 require(abs(float(out@b)-co)<2e-6 and abs(float(out.norm())-1)<2e-6,'matched actual geodesic')
 return out*base.norm(),dict(cosine=co,angle=math.acos(co),norm_before=float(base.norm()),norm_after=float((out*base.norm()).norm()))
class Scope:
 def __init__(self,core,raw,mode,emit):
  require(type(raw)is bytes and mode in ('stock','content','sham'),'literal source/control scope');self.core=core;self.ro=core.dendritic_plateau_readout;self.raw=raw;self.mode=mode;self.emit=emit;self.thread=None;self.open=False;self.in_poles=False;self.current=None;self.records=[];self.prepared=None
 def own(self):require(self.thread==threading.get_ident()and self.core.dendritic_plateau_readout is self.ro,'exact owner/thread')
 @contextlib.contextmanager
 def scope(self):
  core=self.core;ro=self.ro;self.thread=threading.get_ident();supported=PATTERN.fullmatch(self.raw)is not None
  literal={}
  if supported:
   a,b=self.raw.split(b', ');literal={tuple(core.encode_text(a.decode())):'content',tuple(core.encode_text(b.decode())):'query_only'};require(len(literal)==2,'distinct actual clauses')
  pr=core._prepare_language_query;po=core.compute_clause_attractor_poles;cl=core.clause_content_ids;cu=ro.clean_up_stimulus_in_ca3_attractor;de=core._decoder_query
  @functools.wraps(pr)
  def prepare(prompt,q,*a,**kw):
   self.own();require(prompt.encode()==self.raw and not self.open,'actual specific source query');self.open=True
   try:
    r=pr(prompt,q,*a,**kw);q0,ps,*_=r;self.prepared=(q0,tuple(ps));return r
   finally:self.open=False
  @functools.wraps(po)
  def poles(prompt,*a,**kw):
   self.own();require(self.open and prompt.encode()==self.raw,'actual source clause context');self.in_poles=True
   try:return po(prompt,*a,**kw)
   finally:self.in_poles=False;self.current=None
  @functools.wraps(cl)
  def content_ids(ids):
   self.own();out=cl(ids)
   if self.in_poles:self.current=literal.get(tuple(ids))
   return out
  @functools.wraps(cu)
  def cleanup(q,*a,**kw):
   self.own();p,info=cu(q,*a,**kw)
   if self.in_poles and self.current is not None and info and info[0][1]is p and ro.last_top_pole_idx>=0:
    row=int(ro.last_top_pole_idx);self.records.append((p,self.current,row));self.emit(dict(stage='actual_clause_pole',kind=self.current,row=row,q_sha=sha(q),pole_sha=sha(p)))
   self.current=None
   return p,info
  @functools.wraps(de)
  def decoder(q,ps):
   self.own();base=de(q,ps)
   if not supported or self.prepared is None or len(ps)!=2 or q is not self.prepared[0]or any(p is not a for p,a in zip(ps,self.prepared[1])):return base
   matches=[[(kind,row)for v,kind,row in self.records if v is p]for p in ps]
   if not all(len(m)==1 for m in matches)or {m[0][0]for m in matches}!={'content','query_only'}:return base
   target=next(p for p,m in zip(ps,matches)if m[0][0]=='content');out,ctl=pair(base,target,self.mode)
   self.emit(dict(stage='decoder_task_clause',mode=self.mode,stock_query_sha=sha(base),actual_decoder_query_sha=sha(out),source_content_sha=sha(target),native_selected=[dict(kind=m[0][0],row=m[0][1],pole_sha=sha(p))for p,m in zip(ps,matches)],control=ctl));return out
  try:
   with contextlib.ExitStack()as stack:
    for obj,name,fn in [(core,'_prepare_language_query',prepare),(core,'compute_clause_attractor_poles',poles),(core,'clause_content_ids',content_ids),(ro,'clean_up_stimulus_in_ca3_attractor',cleanup),(core,'_decoder_query',decoder)]:stack.enter_context(hook(obj,name,fn))
    yield self
  finally:self.thread=None;self.records.clear();self.prepared=None;require(not self.open and not self.in_poles,'no leaked scope')
