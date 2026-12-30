"""Experimental source-key constrained native CA3 row admission/selection.

Scoped disposable owner only. Source claims are supplied by the literal parser;
native learning retains teacher response in normal CA3 arithmetic AFTER the
source eligibility decision. No target token is inspected for eligibility.
"""
from __future__ import annotations
import contextlib,functools,hashlib,inspect,json,math,os,threading
from pathlib import Path
import numpy as np
import torch
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from source_panel import parse,Source
NATIVE_IMPRINT=ReadoutBanks._imprint_ca3_pole
BANK_SHA='dfece18a5a04bd6b06e59fd911cd47dc79738433aea055f163f608529f1f2294'
MATH_SHA='a86fb528024119647bea157e0e82fe528cfafe908f83b40f8b4072555c13205f'
FIELDS=('w_ca3_attractors','w_ca3_sdr','w_ca3_salience','sdr_column_usage')
TELEMETRY=('last_ca3_no_match','last_consolidated_boost_applied','last_top_pole_idx','last_top_pole_resonance','last_top_pole_salience')
def req(v,m):
 if not v:raise RuntimeError(m)
def sha(x):return hashlib.sha256(x).hexdigest()
def digest(ro):
 h=hashlib.sha256()
 for field in FIELDS:
  t=getattr(ro,field);req(t.device.type=='cpu'and t.dtype==torch.float32 and bool(torch.isfinite(t).all()),'actual CPU bank tensor')
  h.update(field.encode());h.update(str(tuple(t.shape)).encode());h.update(t.detach().contiguous().numpy().tobytes())
 return h.hexdigest()
def relation(s):
 req(type(s)is Source,'exact literal source object');f=parse(s.raw)
 if f is None:return None
 ident=tuple(p.identity.resolve(s.raw).decode('utf-8')for p in f.participants)
 q=f.query_marker.resolve(s.raw).decode('utf-8')
 role='sender'if q in ('Who sent','sender')else'recipient'if q in ('Who received','recipient')else None
 req(role is not None and len(ident)==2 and ident[0]!=ident[1],'literal route identity distinct')
 return (ident,role,'badge'if b'badge color'in f.question.resolve(s.raw)else'identity',f.situation.resolve(s.raw).decode())
class BankView:
 def __init__(self,ro,ix):
  for f in FIELDS[:3]:setattr(self,f,getattr(ro,f)[list(ix)].detach().clone())
  self.sdr_column_usage=ro.sdr_column_usage.detach().clone()
 def _compute_cortical_sdr2048(self,ids,normalize=True):return ReadoutMath.compute_cortical_sdr2048(ids,normalize)
@contextlib.contextmanager
def hook(obj,name,func):
 had=name in vars(obj);old=vars(obj).get(name);setattr(obj,name,func)
 try:yield
 finally:
  req(vars(obj).get(name)is func,'foreign replaced gate hook')
  if had:setattr(obj,name,old)
  else:delattr(obj,name)
class Gate:
 def __init__(self,core,sources,mode,emit,capacity=128,key_fn=relation,parse_fn=parse):
  req(mode in ('stock','keyed','route_sham')and callable(emit)and type(capacity)is int and 1<=capacity<=256,'bounded role gate')
  req(sha(Path(inspect.getsourcefile(ReadoutBanks)).read_bytes())==BANK_SHA and sha(Path(inspect.getsourcefile(ReadoutMath)).read_bytes())==MATH_SHA,'exact stock native bank methods')
  self.core=core;self.ro=core.dendritic_plateau_readout;self.sources={s.source_id:s for s in sources};self.mode=mode;self.emit=emit;self.capacity=capacity;self.key_fn=key_fn;self.parse_fn=parse_fn;self.rows=[];self.thread=None;self.active=None;self.batch=None;self.train_sources=[];self.writes=[];self.traces=[]
  req(len(self.ro.w_ca3_attractors)==0 and len(self.sources)==len(sources),'fresh owner and exact sources')
  train=[s for s in sources if s.split=='train'];keys={s.source_id:key_fn(s)for s in train};req(all(v is not None for v in keys.values()),'actual source group authority')
  g=np.random.default_rng(81459);perm=g.permutation(len(train));self.sham={s.source_id:keys[train[int(i)].source_id]for s,i in zip(train,perm)}
 def check(self):
  req(self.thread==(os.getpid(),threading.get_ident())and self.core.dendritic_plateau_readout is self.ro and len(self.rows)==len(self.ro.w_ca3_attractors),'exact live relation gate owner/row scope')
 def key(self,s):
  return self.sham.get(s.source_id)if self.mode=='route_sham'else self.key_fn(s)
 def source_event(self,r):
  self.check()
  if r['stage']=='hmce_begin':
   req(self.active is None and r['source']in self.sources,'one actual source preparation')
   s=self.sources[r['source']];req(r['raw_sha']==s.digest and r['split']==s.split,'exact source observation')
   # actual source BPE proof from NativeScope. No teacher answer/ID.
   k=self.key(s);actual=(s,k,tuple(r['prompt_ids']))
   self.active=actual
   if self.batch is not None:
    i=len(self.train_sources);req(r['train']and i<len(self.batch)and self.batch[i]==s.source_id and k is not None,'sealed train source schedule')
    self.train_sources.append(actual)
  elif r['stage']=='hmce_selected':
   req(self.active is not None and r['source']==self.active[0].source_id,'same source preparation completion');self.active=None
 def row_digest(self):
  return sha(json.dumps([sorted(repr(z)for z in row)for row in self.rows],sort_keys=True).encode())
 @contextlib.contextmanager
 def scope(self,batch=None):
  req(self.thread is None and self.active is None,'one owner gate scope')
  self.thread=(os.getpid(),threading.get_ident());self.batch=tuple(batch)if batch is not None else None;self.train_sources=[];self.writes=[];self.traces=[]
  ro=self.ro;old_cleanup=ro.clean_up_stimulus_in_ca3_attractor;old_trace=ro.register_episode_trace
  old_native=ReadoutBanks._imprint_ca3_pole;req(old_native is NATIVE_IMPRINT,'native writer already wrapped')
  @functools.wraps(old_cleanup)
  def cleanup(q,*args,**kwargs):
   self.check()
   if self.active is None or self.mode=='stock':return old_cleanup(q,*args,**kwargs)
   s,k,_=self.active;ix=[i for i,rs in enumerate(self.rows)if k is not None and k in rs]
   if not ix:
    result=old_cleanup(q,*args,**kwargs);self.emit(dict(stage='relation_read',source=s.source_id,eligible=0,authority=False,fallback=True,selected=int(ro.last_top_pole_idx)));return result
   sub=BankView(ro,ix);p,info=ReadoutMath.clean_up_stimulus_in_ca3_attractor(sub,q,*args,**kwargs)
   local=int(sub.last_top_pole_idx);row=ix[local]if local>=0 else -1
   for f in TELEMETRY:setattr(ro,f, row if f=='last_top_pole_idx'else getattr(sub,f))
   self.emit(dict(stage='relation_read',source=s.source_id,eligible=len(ix),authority=False,fallback=False,selected=row))
   return p,info
  @functools.wraps(old_native)
  def imprint(readout,query,stimulus_ids,response_content_ids,f_mod):
   self.check();i=len(self.writes)
   req(self.batch is not None and readout is ro and len(self.train_sources)==len(self.batch) and i<len(self.batch),'actual sealed native batch')
   s,k,inputs=self.train_sources[i];req(s.source_id==self.batch[i] and s.split=='train'and k is not None and all(t in inputs for t in stimulus_ids),'actual source BPE join')
   req(query.dtype==torch.float32 and query.device.type=='cpu'and query.shape==(64,)and bool(torch.isfinite(query).all()),'actual normalized native q')
   n=len(self.rows);before=digest(ro);side0=self.row_digest();sourcekey=self.key_fn(s)
   eligible=list(range(n))if self.mode=='stock'else [j for j,rs in enumerate(self.rows)if k in rs]
   if self.mode=='stock':
    row=old_native(ro,query,stimulus_ids,response_content_ids,f_mod)
    req(len(ro.w_ca3_attractors)in(n,n+1),'native row change')
    if row==n:self.rows.append({k})
    else:self.rows[row].add(k)
    conflict=len(self.rows[row])>1
   else:
    # Decide only from source eligibility and ACTUAL query, no teacher response
    # inspection before the native arithmetic stage.
    sims=ro.w_ca3_attractors[eligible]@query if eligible else torch.empty(0)
    merge=bool(len(sims)and float(sims.max())>=.985)
    req(merge or n<self.capacity,'bounded candidate admission abstained')
    old={f:getattr(ro,f) for f in FIELDS};sub=BankView(ro,eligible)
    local=old_native(sub,query,stimulus_ids,response_content_ids,f_mod)
    req(len(sub.w_ca3_attractors)in(len(eligible),len(eligible)+1),'actual native subset arithmetic')
    candidate=BankView(ro,list(range(n)));oldrows=[set(r)for r in self.rows]
    if local<len(eligible):
     req(merge,'native subset merge discrepancy');row=eligible[local]
     for f in FIELDS[:3]:getattr(candidate,f)[row].copy_(getattr(sub,f)[local])
    else:
     req(not merge and local==len(eligible),'native subset append discrepancy');row=n
     for f in FIELDS[:3]:setattr(candidate,f,torch.cat([getattr(candidate,f),getattr(sub,f)[local:local+1]],dim=0))
    candidate.sdr_column_usage=sub.sdr_column_usage.clone()
    for j in range(n):
     if j==row:continue
     req(all(torch.equal(getattr(candidate,f)[j],getattr(ro,f)[j])for f in FIELDS[:3]),'unrelated row changed')
    req(digest(ro)==before,'live owner mutated before stage')
    try:
     for f in FIELDS:setattr(ro,f,getattr(candidate,f))
     if row==n:self.rows.append({k})
     else:self.rows[row].add(k)
     req(digest(ro)==digest(candidate) and len(self.rows)==len(ro.w_ca3_attractors),'actual native atomic stage receipt')
    except BaseException:
     for f,v in old.items():setattr(ro,f,v)
     self.rows=oldrows;raise
    conflict=False
   rec=dict(stage='relation_write',source=s.source_id,source_key=repr(sourcekey),route_key=repr(k),raw_sha=s.digest,eligible=eligible,row=row,new=row==n,cross_route_merge=conflict,bank_before=before,bank_after=digest(ro),side_before=side0,side_after=self.row_digest(),query_sha=sha(query.detach().numpy().tobytes()),actual_stimulus_ids=list(stimulus_ids))
   self.writes.append(rec);self.emit(rec);return row
  @functools.wraps(old_trace)
  def trace(row,token_ids):
   self.check();i=len(self.traces);req(i<len(self.writes)and self.writes[i]['row']==row,'actual native trace row join')
   x=old_trace(row,token_ids);self.traces.append(row);self.emit(dict(stage='relation_trace',source=self.writes[i]['source'],row=row,status=x));return x
  try:
   with contextlib.ExitStack()as stack:
    stack.enter_context(hook(ro,'clean_up_stimulus_in_ca3_attractor',cleanup))
    if self.batch is not None:
     stack.enter_context(hook(ReadoutBanks,'_imprint_ca3_pole',staticmethod(imprint)))
     stack.enter_context(hook(ro,'register_episode_trace',trace))
    yield self
   req(self.active is None,'no leaked source')
   if self.batch is not None:req(len(self.train_sources)==len(self.writes)==len(self.traces)==len(self.batch),'complete actual native writer evidence')
  finally:
   self.thread=None;self.batch=None;self.active=None
