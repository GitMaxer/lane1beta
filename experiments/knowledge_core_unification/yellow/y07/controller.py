"""Disposable native adapter for exact shared cue-only SourceScope.
No fact trace activation; source geometry alone, actual clause/selection identity.
"""
import contextlib,weakref,functools
import torch
from torch.nn import functional as F
import panel as rp
import proposal as pp
import credit_scope as cs
import scoped_writer as sw
import stable_scoped_query as sq
from pilot_scope import LiteralOccurrence,Registry,PilotScope,capture_bank
from reader import ReadLease,Decision
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
from ziwago.organism.trainer_handoff import data_sha256

def req(x,m):
 if not x:raise RuntimeError(m)
def occ(sid,raw,s,revision=0):
 return LiteralOccurrence(rp.SCOPE,sid,revision,sid+':'+s.role+':'+str(s.start),raw,s.start,s.end,s.role,'place'if s.role=='context'else'person',s.literal)
class Writer(sw.ScopedWriter):
 def __init__(self,core,events,facts):
  self.core=weakref.ref(core);self.ro=core.dendritic_plateau_readout;req(len(self.ro.w_ca3_attractors)==0,'fresh owner')
  self.events={e.source_id:e for e in events};self.prompt_events={e.prompt:e for e in events};self.registry=Registry();self.receipts={}
  for e in events:
   ars=(occ(e.source_id,e.raw,e.cue,e.revision),occ(e.source_id,e.raw,e.context,e.revision))
   for r in ars:self.registry.add(r)
   self.receipts[e.source_id]=ars
  fsrc=Registry();self.fact_registry=pp.FactSlotRegistry(fsrc)
  for f in facts:
   rs=tuple(occ(f.source_id,f.raw,s)for s in (f.giver,f.receiver,f.context))
   for r in rs:fsrc.add(r)
   self.fact_registry.observe(pp.FactObservation(f.source_id,f.group,*rs))
  self.scope=PilotScope(self.ro,self.registry,capacity=32);self.rows=();self.opposite=False;self.closed=False;self.current_event=None;self.current_receipt=None;self.actual_sources=[];self.writer_active=False;self.initial_bank=capture_bank(self.ro).digest()
 def close(self):
  self.fact_registry.close();super().close()
class Controller(sq.QueryController):
 def __init__(self,core,writer,mode,emit):
  super().__init__(core,writer,'stable_role',emit);self.relation_mode=mode;self.source_scope=None;self.clauses=[];self.proposals=[]
 def end_query(self):
  if self.source_scope is not None:self.source_scope.close()
  self.source_scope=None;self.clauses=[];self.proposals=[];super().end_query()
 def begin(self,prompt,train):
  self.end_query();self.writer._check(self.core);self.prompt_ids=tuple(self.core.encode_text(prompt));self.event=self.writer.prompt_events.get(prompt)
  self.lease=ReadLease(self.ro,self.writer.scope,self.writer.rows);self.receipt=None
  if self.event is not None:
   cue,ctx=self.writer.receipts[self.event.source_id];scope=pp.SourceScope(self.core,self.event,cue,ctx,self.writer.registry,self.writer.fact_registry,self.prompt_ids,_GPT2_BYTE_DECODER,self.writer.events);self.source_scope=scope
   if scope._source_valid:self.receipt=cue
   if train:
    req(self.writer.writer_active and self.event.split=='train'and self.receipt is not None,'current actual train cue')
    self.writer.actual_sources.append((self.event.source_id,cue,self.prompt_ids,tuple(scope._spans.items())))
  elif train:raise RuntimeError('missing train source')
  self.writer.current_event=self.event;self.writer.current_receipt=self.receipt
  self.emit(dict(stage='relation_begin',source=self.event.source_id if self.event else None,cue=self.receipt.key if self.receipt else None,actual_source_ids=list(self.prompt_ids),train=train))
 def cleanup(self,q,q_sdr2048=None,beta=18.,recent_poles=None):
  self.lease._check(self.ro);s=self.source_scope;p=None
  if s is not None:
   matches=[c for c in self.clauses if c.q is q];req(len(matches)<=1,'actual clause identity ambiguous')
   if matches:p=s.propose(self.core,matches[0],q,'source_only')
  if p is None:
   d=Decision('NO_AUTHORITY',F.normalize(q.detach(),dim=0).clone(),(),dict(row=None,resonance=0.,salience=1.,no_match=True,consolidated_boost=False),reason=s.last_reason if s else 'no_source')
  else:
   d=self.lease.cleanup(self.ro,self.event.prompt,self.receipt,p.anchor64,q_sdr2048,recent_poles=recent_poles)
   req(d.status!='STOCK_NO_WITNESS'and not d.execution_permitted,'no stock authority fallback')
   self.proposals.append((d.vector,p,d))
  t=d.telemetry;self.ro.last_top_pole_idx=-1 if t['row']is None else t['row'];self.ro.last_top_pole_resonance=t['resonance'];self.ro.last_top_pole_salience=t['salience'];self.ro.last_ca3_no_match=t['no_match'];self.ro.last_consolidated_boost_applied=t['consolidated_boost'];self.decisions.append(d)
  self.emit(dict(stage='relation_cleanup',source=self.event.source_id if self.event else None,proposal=p is not None,row=d.receipt.row if d.receipt else None,authority=d.authority,reason=d.reason,anchor=pp.td(p.anchor64)if p else None,context=pp.td(p.context_residual64)if p else None,raw=pp.td(q),selected=pp.td(d.vector)))
  return d.vector,list(d.candidates)
 def telemetry(self,poles,resonances):
  super().telemetry(poles,resonances);actual=poles[0];hit=[(p,d)for v,p,d in self.proposals if v is actual];req(len(hit)<=1,'ambiguous actual selected proposal')
  if hit:
   p,d=hit[0];self.source_scope.bind_selected(self.core,p,actual)
   self.emit(dict(stage='relation_selected',source=p.cue.source_id,anchor=pp.td(p.anchor64),context=pp.td(p.context_residual64),actual=pp.td(actual),row=d.receipt.row if d.receipt else None,authority=d.authority,execution_permitted=False))
 @contextlib.contextmanager
 def scope(self,training=False):
  old=self.core.compute_stimulus_vec64
  def stimulus(ids,*a,**kw):
   q=old(ids,*a,**kw)
   if self.source_scope is not None:
    c=self.source_scope.capture_clause(self.core,ids,q)
    if c is not None:self.clauses.append(c)
   return q
  # Exact shared token-credit seam, with newer shared common degeneracy mix.
  scope=cs.NativeTokenScope(self.core,self,self.relation_mode,lambda r:self.emit(r))
  with super().scope(training=training),sw.hook(self.core,'compute_stimulus_vec64',stimulus),sw.hook(cs.native_transport,'mix_native',pp.mix_native),scope.scope():yield
