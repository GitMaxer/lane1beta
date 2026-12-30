"""Preserve actual short literal ref/mass BPE evidence, no answer or output lookup."""
from __future__ import annotations
import contextlib,functools,hashlib,threading,base64
from dataclasses import dataclass

def require(v,m):
 if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
@dataclass(frozen=True)
class LiteralSource:
 raw:bytes
 ids:tuple
 pieces:tuple
 protected:tuple
 @property
 def digest(self):return sha(self.raw)

def source_witness(raw,ids,pieces,spans):
 require(type(raw)is bytes and len(ids)==len(pieces)and b''.join(pieces)==b' '+raw,'exact source/actual BPE bytes')
 require(all(type(i)is int and i>=0 for i in ids)and all(type(p)is bytes and p for p in pieces),'actual literal token pieces')
 require(all(type(a)is int and type(b)is int and 0<=a<b<=len(raw)for a,b in spans),'exact observed literal spans')
 bounds=[];n=0
 for p in pieces:bounds.append((n,n+len(p)));n+=len(p)
 sites=tuple(i for i,(l,r)in enumerate(bounds)if any(l<b+1 and r>a+1 for a,b in spans))
 require(all(any(l<b+1 and r>a+1 for l,r in bounds)for a,b in spans),'each protected source span BPE witness')
 return LiteralSource(raw,tuple(ids),tuple(pieces),sites)

def choose(src,selected,mode):
 """All output sites actually occur in src, stock selection positional verified."""
 require(mode in ('stock','preserve','sham'),'declared filter control')
 stock_set=set(selected);stock=[i for i,t in enumerate(src.ids)if t in stock_set];require([src.ids[i]for i in stock]==list(selected),'stock deterministic token selection, not guessed occurrence')
 missing=[i for i in src.protected if i not in stock];candidates=set(range(len(src.ids)))-set(stock)-set(src.protected);sham=[]
 for i in missing:
  if not candidates:break
  j=min(candidates,key=lambda j:(abs(j-i),j));sham.append(j);candidates.remove(j)
 qualified=len(sham)==len(missing)and bool(missing)
 if not qualified or mode=='stock':extra=[]
 elif mode=='preserve':extra=missing
 else:extra=sham
 sites=sorted(set(stock)|set(extra));out=[src.ids[i]for i in sites]
 return out,dict(status='qualified'if qualified else 'no_missing_or_matched_source_budget',mode=mode,source_sha=src.digest,stock_sites=stock,protected_sites=list(src.protected),missing=missing,matched_sham_sites=sham,added_sites=extra,actual_sites=sites,stock_ids=list(selected),actual_ids=out,stock_count=len(stock),actual_count=len(sites))
@contextlib.contextmanager
def hook(obj,name,fn):
 had=name in vars(obj);old=vars(obj).get(name);setattr(obj,name,fn)
 try:yield
 finally:
  require(vars(obj).get(name)is fn,'foreign source hook')
  if had:setattr(obj,name,old)
  else:delattr(obj,name)

class FilterScope:
 def __init__(self,core,raw,parse,mode,emit):
  self.core=core;self.raw=raw;self.parse=parse;self.mode=mode;self.emit=emit;self.thread=None;self.active=False;self.in_poles=False;self.witness=None
 def own(self):require(self.thread==threading.get_ident(),'exact thread')
 @contextlib.contextmanager
 def scope(self):
  from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
  self.thread=threading.get_ident();core=self.core;f=self.parse(self.raw);require(f is not None,'literal ref/mass source')
  ids=tuple(core.encode_text(self.raw.decode()));pieces=tuple(bytes(_GPT2_BYTE_DECODER[c]for c in core._id_to_token_raw[t])for t in ids);spans=[(p.start,p.end)for entity in f.participants for p in (entity.identity,entity.measurement)];self.witness=source_witness(self.raw,ids,pieces,spans)
  pr=core._prepare_language_query;cl=core.clause_content_ids;st=core.compute_stimulus_vec64;po=core.compute_clause_attractor_poles;sd=core.ca3_sdr_address
  p_strip=" .,!?;:'()[]{}"+chr(34)
  ro=core.dendritic_plateau_readout;actual_sdr=ro._compute_cortical_sdr2048
  stock4=[t for t in ids if len(core.decode_token(t).strip(p_strip))>=4 and core.decode_token(t).strip(p_strip).lower()not in core.CONTENT_STOP]or list(ids)
  def selected(a,point):
   out,receipt=choose(self.witness,a,self.mode);self.emit(dict(stage='typed_filter',point=point,**receipt));return out
  @functools.wraps(pr)
  def prepare(prompt,q,*a,**kw):
   self.own();require(not self.active and prompt.encode()==self.raw,'exact actual source query');self.active=True
   self.emit(dict(stage='source_begin',source_sha=self.witness.digest,raw=prompt,ids=list(ids),protected=list(self.witness.protected),spans=spans,mode=self.mode))
   try:return pr(prompt,q,*a,**kw)
   finally:self.active=False
  @functools.wraps(po)
  def poles(prompt,*a,**kw):
   self.own();require(self.active and prompt.encode()==self.raw and not self.in_poles,'exact selected source clause context');self.in_poles=True
   try:return po(prompt,*a,**kw)
   finally:self.in_poles=False
  @functools.wraps(cl)
  def clause(t):
   self.own();out=cl(t)
   if self.active and self.in_poles and tuple(t)==ids:return selected(out,'primary_clause')
   return out
  @functools.wraps(st)
  def stimulus(t):
   self.own()
   given=list(t);delivered=selected(t,'fallback_stimulus')if self.active and self.in_poles and given==stock4 else t;value=st(delivered)
   if self.active and self.in_poles:
    b=value.detach().cpu().contiguous().numpy().tobytes();self.emit(dict(stage='actual_native_stimulus',input_ids=given,delivered_ids=list(delivered),vector_sha=sha(b),vector64_b64=base64.b64encode(b).decode()))
   return value
  @functools.wraps(sd)
  def address(text,t):
   self.own()
   if self.active and self.in_poles and text.encode()==self.raw and list(t)==stock4:return sd(text,selected(t,'fallback_sdr'))
   return sd(text,t)
  @functools.wraps(actual_sdr)
  def sdr(t,*a,**kw):
   self.own();value=actual_sdr(t,*a,**kw)
   if self.active and self.in_poles:
    b=value.detach().cpu().contiguous().numpy().tobytes();self.emit(dict(stage='actual_native_sdr',delivered_ids=list(t),sdr_sha=sha(b)))
   return value
  try:
   with contextlib.ExitStack()as stack:
    for name,fn in [('_prepare_language_query',prepare),('compute_clause_attractor_poles',poles),('clause_content_ids',clause),('compute_stimulus_vec64',stimulus),('ca3_sdr_address',address)]:stack.enter_context(hook(core,name,fn))
    stack.enter_context(hook(ro,'_compute_cortical_sdr2048',sdr))
    yield self
  finally:self.thread=None;require(not self.active and not self.in_poles,'no leaked source scope')
