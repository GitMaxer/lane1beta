"""R12/G13 actual-object chronological source witness; no owner or answer access."""
from __future__ import annotations
import contextlib,functools,hashlib,math
import numpy as np
import torch
from source_protocol_common import canonical,sha,require
from chronological_source_protocol import parse

def digest(x):return sha(x.detach().cpu().contiguous().numpy().tobytes())
def tensor(x):
 import base64
 b=x.detach().cpu().contiguous().numpy().tobytes();return dict(shape=list(x.shape),dtype=str(x.detach().cpu().numpy().dtype),sha256=sha(b),b64=base64.b64encode(b).decode())
@contextlib.contextmanager
def hook(o,n,f):
 had=n in vars(o);old=vars(o).get(n);setattr(o,n,f)
 try:yield
 finally:
  require(vars(o).get(n)is f,'foreign chronology hook')
  if had:setattr(o,n,old)
  else:delattr(o,n)

def subseq(a,b):
 i=0
 for q in a:
  if i<len(b)and q==b[i]:i+=1
 return i==len(b)

def protected(source_event,retained):
 """Strict occurrence witness: a site is forced iff deletion makes retained subsequence impossible."""
 b=source_event['standalone_expected_bpe'];ids=b['ids'];base=source_event['span']['start'];fields={}
 for role,p in source_event['participants'].items():
  for field in ('ref','mass','kind','texture'):
   a,z=p[field]['start']-base,p[field]['end']-base
   fields[role+'.'+field]=[i for i,(l,r)in enumerate(b['bounds'])if l<z+1 and r>a+1]
 a,z=source_event['label']['start']-base,source_event['label']['end']-base;fields['label']=[i for i,(l,r)in enumerate(b['bounds'])if l<z+1 and r>a+1]
 require(subseq(ids,retained),'actual retained IDs subsequence')
 forced={i for i in range(len(ids))if not subseq(ids[:i]+ids[i+1:],retained)}
 return dict(overall=all(set(s)<=forced and s for s in fields.values()),fields={k:dict(expected_sites=v,forced_sites=[i for i in v if i in forced],complete=bool(v)and set(v)<=forced)for k,v in fields.items()},forced_sites=sorted(forced))

class ChronologyScope:
 """Strict observational wrapper around actual native retrieval/physical preparation/decoder.
 No owner initialized here. reverse mode changes only qualified order after native selection;
 live cleanup objects and exact current bank row must witness both source events.
 """
 def __init__(self,core,source,emit,mode='stock',cue=None):
  require(mode in ('stock','reverse','bridge','rotated'),'mode');self.core=core;self.ro=core.dendritic_plateau_readout;self.source=source;self.emit=emit;self.mode=mode;self.cue=cue;self.active=False;self.pending=None;self.calls=[];self.selected=None;self.prepared=False;self.decoded=False;self.canonical_ok=False;self.full_bpe_ok=False;self.prep_steps=[]
  raw=source['raw'].encode();require(sha(raw)==source['raw_sha'],'exact frozen source');self.frame=parse(raw);self.clauses=[e['span']['literal']for e in source['events']]+[source['query']['span']['literal']];self.expected=[e['standalone_expected_bpe']['ids']for e in source['events']]+[source['query']['standalone_expected_bpe']['ids']];require([e['span']['literal']for e in self.frame['events']]==self.clauses[:2],'exact event witnesses')
 def log(self,stage,**rec):self.emit(dict(stage=stage,source=self.source['source_id'],source_sha=self.source['raw_sha'],mode=self.mode,**rec))
 def refuse(self,why):self.log('chronology_refused',reason=why);self.selected=None
 def auth(self,value):
  bank=self.ro.w_ca3_attractors
  c=[r for r in self.calls if r.get('value')is value and r.get('bank')is bank and r.get('version')==bank._version and 0<=r.get('row',-1)<len(bank)and torch.equal(value,r['snapshot'])and torch.equal(value,bank[r['row']])]
  return c[0]if len(c)==1 else None
 @contextlib.contextmanager
 def scope(self):
  core,ro=self.core,self.ro;old_poles=core.compute_clause_attractor_poles;old_encode=core.encode_text;old_content=core.clause_content_ids;old_vec=core.compute_stimulus_vec64;old_sdr=ro._compute_cortical_sdr2048;old_cleanup=ro.clean_up_stimulus_in_ca3_attractor;old_rewrite=core.role_filler_binder.rewrite_utterance_to_canonical_for_ca3;old_prep=core._prepare_language_sequence;old_decode=core._decoder_query
  def rewrite(raw,*a,**kw):
   z=old_rewrite(raw,*a,**kw)
   if self.active:
    self.canonical_ok=(raw==self.source['raw'] and z==raw);self.log('chronology_canonical',exact=self.canonical_ok,actual_sha=sha(z.encode()))
   return z
  def encode(raw,*a,**kw):
   ids=old_encode(raw,*a,**kw)
   if raw==self.source['raw']:
    self.full_bpe_ok=list(ids)==self.source['bpe']['ids'];self.log('chronology_full_bpe',exact=self.full_bpe_ok,actual_ids=list(ids))
   if self.active:
    # No guesses: exact literal source standalone clause and expected BPE only.
    self.pending=None
    if raw in self.clauses:
     j=self.clauses.index(raw);self.pending=dict(ordinal=j,clause=raw,ids=list(ids),exact=list(ids)==self.expected[j])
   return ids
  def content(ids,*a,**kw):
   z=old_content(ids,*a,**kw)
   if self.active and self.pending is not None:
    p=self.pending
    if p['exact'] and list(ids)==p['ids'] and subseq(p['ids'],list(z)):
     p['content']=list(z)
     if p['ordinal']<2:p['protected']=protected(self.source['events'][p['ordinal']],p['content'])
    else:self.pending=None
   return z
  def vec(ids,*a,**kw):
   z=old_vec(ids,*a,**kw)
   if self.active and self.pending is not None:
    p=self.pending
    if list(ids)==p.get('content'):p['q']=z;p['q_sha']=digest(z)
    else:self.pending=None
   return z
  def sdr(ids,*a,**kw):
   z=old_sdr(ids,*a,**kw)
   if self.active and self.pending is not None:
    p=self.pending
    if list(ids)==p.get('content') and 'q'in p:p['sdr']=z;p['sdr_sha']=digest(z)
    else:self.pending=None
   return z
  def cleanup(q,*a,**kw):
   p=self.pending;self.pending=None;z,info=old_cleanup(q,*a,**kw)
   if not self.active:return z,info
   if p is None or p.get('q')is not q or p.get('sdr')is not kw.get('q_sdr2048') or digest(q)!=p.get('q_sha')or digest(kw['q_sdr2048'])!=p.get('sdr_sha'):
    self.log('chronology_cleanup_unassigned',actual_q=tensor(q),match=bool(info));return z,info
   bank=ro.w_ca3_attractors;row=int(ro.last_top_pole_idx) if info else -1;score=float(info[0][0])if info else 0.;valid=bool(info and info[0][1]is z and 0<=row<len(bank)and torch.equal(z,bank[row])and score>=.25 and torch.isfinite(z).all())
   self.log('chronology_clause_cleanup',ordinal=p['ordinal'],actual_ids=p['ids'],retained=p['content'],protected=p.get('protected'),q=tensor(q),sdr=tensor(p['sdr']),selected=tensor(z),row=row,resonance=score,object_authority=valid)
   if valid:p.update(value=z,bank=bank,version=bank._version,snapshot=z.detach().clone(),row=row,resonance=score);self.calls.append(p)
   return z,info
  def poles(raw,*a,**kw):
   if raw!=self.source['raw']:return old_poles(raw,*a,**kw)
   require(not self.active and self.selected is None,'single chronology retrieval scope');self.active=True
   try:z=old_poles(raw,*a,**kw)
   finally:self.active=False
   auth=[self.auth(v)for v in z];
   if not self.canonical_ok or len(z)!=2 or any(v is None for v in auth)or [p['ordinal']for p in auth]!=[0,1] or auth[0]['row']==auth[1]['row']or torch.equal(z[0],z[1])or float(torch.dot(z[0],z[1]))>.88:
    self.refuse('native selection not two exact distinct chronological source-event objects');return z
   self.selected=tuple(auth);self.log('chronology_selected',rows=[p['row']for p in auth],selected=[tensor(v)for v in z],protected=[p['protected']for p in auth],qualified_source_evidence=all(p['protected']['overall']for p in auth));
   return z
  def prep(q,clause_poles=None,*a,**kw):
   pp=[q]if clause_poles is None else list(clause_poles);auth=[self.auth(v)for v in pp];order=[1,0]if self.mode=='reverse'else[0,1]
   if self.selected is None or len(pp)!=2 or any(v is None for v in auth)or [p['ordinal']for p in auth]!=[0,1] or q is not pp[0]:return old_prep(q,clause_poles,*a,**kw)
   # Reverse physical preparation only; leave native selection object/row telemetry
   # and q/poles returned to actual decoder unchanged.
   forwarded=pp[::-1]if self.mode=='reverse'else pp
   old_stepname='_single_tick_cortical_step'if kw.get('fast',False)else'_cortical_step';old_step=getattr(core,old_stepname)
   def step(v,*a,**kw):
    i=len(self.prep_steps);self.prep_steps.append(v.detach().clone());out=old_step(v,*a,**kw);self.log('chronology_actual_prep_step',position=i,actual_input=tensor(v),expert_names=list(out.active_expert_names));return out
   with hook(core,old_stepname,step):z=old_prep(forwarded[0],forwarded,*a,**kw)
   motor=torch.nn.functional.normalize(torch.roll(forwarded[-1],shifts=1,dims=-1),p=2,dim=-1)
   self.prepared=(len(self.prep_steps)==3 and torch.equal(self.prep_steps[0],forwarded[0])and torch.equal(self.prep_steps[1],forwarded[1])and torch.equal(self.prep_steps[2],motor));self.log('chronology_prepared',qualified=self.prepared,order=order,input_sha=[digest(x)for x in self.prep_steps]);return z
  def decode(q,pp):
   z=old_decode(q,pp);auth=[self.auth(v)for v in pp];order=[0,1]
   if not self.prepared or not self.full_bpe_ok or len(pp)!=2 or any(a is None for a in auth)or [p['ordinal']for p in auth]!=order:
    self.log('chronology_decoder_stock',reason='authority_or_preparation_or_full_bpe_unqualified',actual=tensor(z));return z
   y=z
   if self.mode in ('bridge','rotated')and self.cue and all(p['protected']['overall']for p in auth):
    candidate=self.cue(z,pp[0],self.mode)
    if isinstance(candidate,torch.Tensor)and candidate.shape==z.shape and candidate.dtype==z.dtype and candidate.device==z.device and bool(torch.isfinite(candidate).all()) and abs(float(candidate.norm()-z.norm()))<2e-6 and float(torch.dot(torch.nn.functional.normalize(candidate,dim=0),torch.nn.functional.normalize(z,dim=0)))>=math.cos(.10)-2e-6:y=candidate
    else:self.log('chronology_bridge_refused',reason='invalid latent cue shape/norm/angle')
   self.decoded=True;self.log('chronology_decoder',native=tensor(z),actual=tensor(y),modified=y is not z,order=order);return y
  with contextlib.ExitStack()as stack:
   for o,n,f in ((core,'compute_clause_attractor_poles',poles),(core,'encode_text',encode),(core,'clause_content_ids',content),(core,'compute_stimulus_vec64',vec),(ro,'_compute_cortical_sdr2048',sdr),(ro,'clean_up_stimulus_in_ca3_attractor',cleanup),(core.role_filler_binder,'rewrite_utterance_to_canonical_for_ca3',rewrite),(core,'_prepare_language_sequence',prep),(core,'_decoder_query',decode)):stack.enter_context(hook(o,n,f))
   yield self
