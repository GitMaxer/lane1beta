"""Detached capability over actual exclusive Gate; no monkey patch or raw field cache."""
from dataclasses import dataclass
from hashlib import sha256
from experiments.knowledge_core_unification.hkb.contract import Observation,encode,require
from experiments.knowledge_core_unification.hkb.body import _id,_receipt
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from factor import sha,score,Policy,FACTORS
from world import FACETS,descriptor_key,IROLES

def same(a,b):return all(getattr(a,k)==getattr(b,k) for k in ('status','identity','anchor','events','groups','pins','intervals','facets'))
def full(owner,key):
 q=_probe(key);f=factual(owner,q);require(same(f.evidence,owner.read(q.wire(),exhaustive=True)),'source proof mismatch');return f

def factor(prefix,reg):
 if tuple(prefix[:3])!=reg:return None
 for f in FACTORS:
  if prefix[3] in (f+'-descriptor',f+'-input',f+'-supervision'):return f
 return None

def keys(body,reg):
 return {p for p,v in body.gate.incidence.postings.items() if v and factor(p,reg)}
def keyfull(owner,p):
 rolepair=owner.roles[p[3]];return p+(rolepair[1-rolepair.index(p[4])],)
def fingerprint(body,p):
 # Hash exact source incidence, source factual evidence, masks and paired field;
 # digest only retained (no raw field, owner journal or duplicated observations).
 g=body.gate;event_counts=g.incidence.postings.get(p,{})
 if not event_counts:return None
 f=full(body.owner,keyfull(body.owner,p));return sha((p,sorted(event_counts.items()),f.evidence.status,f.evidence.identity,f.evidence.anchor,f.evidence.events,f.evidence.groups,f.evidence.pins,f.evidence.intervals,f.evidence.facets,f.paired.rows,f.levels,hex(f.micro_mask),hex(f.level_mask),hex(f.conflict_mask),hex(f.insufficient_mask)))

def inventory(body,reg):
 body._source_ready();st=body._state();require(st[1] is not None,'source memory pending');ks=keys(body,reg);out={p:fingerprint(body,p) for p in ks};require(body._state()==st,'source changed');return out

def capture(body,ops):
 # Planned sources only seed the pre-commit closure. After successful commit,
 # filter by actual append-only journal operations so replay-only rows cannot
 # invalidate a factor alongside unrelated real writes.
 owner=body.owner;by_source={}
 for op in ops:
  if type(op)is Write:
   new=Observation.parse(op.packet,owner.parameters);sid=new.source;rows=[new]
  elif type(op)is Revoke:sid=op.receipt[0];rows=[]
  else:raise ValueError('typed operation')
  old=owner._active.get(sid)
  if old is not None:rows.append(old[1])
  events,direct=by_source.setdefault(sid,(set(),set()))
  for row in rows:
   e=_id(row.scope,row.event);events.add(e);direct.update(owner._keys(row))
  for e in events:direct.update(body.gate.incidence.events.get(e,{}))
 return by_source

def mutation(body,ops):
 before=body._state();body._source_ready();cursor=len(body.owner._journal);planned=capture(body,ops);change=body.write(ops);after=body._state();require(change.status=='source_and_memory_current' and after[0]==change.source_epoch and after[1]==change.generation and after[2]==change.source_directory,'pending or invalid source write');body._source_ready()
 actual=set()
 for op,raw in body.owner._journal[cursor:]:actual.add(Observation.parse(raw,body.owner.parameters).source if op=='write' else raw[0])
 require(actual<=planned.keys(),'unknown committed source');events=set();direct=set()
 for sid in actual:
  es,ks=planned[sid];events.update(es);direct.update(ks)
 for e in events:direct.update(body.gate.incidence.events.get(e,{}))
 require(body.gate.guard.tracker.touched['postings']<=direct,'incomplete mutation closure')
 return before,after,change,direct

class Capability:
 def __init__(self,items,policy,expected_sha):
  require(sha(policy)==expected_sha,'trusted policy issuance required');self.policy=policy;self.policy_sha=expected_sha;self.items=tuple(items);self.states={};self.refs={};self.valid={f:True for f in FACTORS};self.reads=0;self.epoch_count=0;self.invalid=[]
  for name,body,reg in self.items:
   require(name not in self.states,'duplicate owner capability');self.states[name]=(body,body._state(),reg);self.refs[name]=inventory(body,reg);self.reads+=len(self.refs[name])
  self.baseline_sha={name:sha(sorted(v.items())) for name,v in self.refs.items()};self.index_sha=sha(self.baseline_sha)
 def current(self):
  require(sha(self.policy)==self.policy_sha,'policy changed')
  for body,st,reg in self.states.values():body._source_ready();require(body._state()==st,'outside capability source advance')
 def update(self,name,ops):
  self.current();body,st,reg=self.states[name];before,after,change,closure=mutation(body,ops);require(before==st,'stale source')
  touched={p for p in closure if factor(p,reg)};diff=[]
  for p in sorted(touched):
   actual=fingerprint(body,p);self.reads+=int(actual is not None);old=self.refs[name].get(p)
   if actual!=old or after[0]!=before[0]:
    # A committed relevant operation may restore the exact active set within
    # the same CAS (ABA). Retire that factor on actual journal touch, not only
    # final fingerprint difference. No replay-only journal entries exist.
    f=factor(p,reg);self.valid[f]=False;self.invalid.append((name,f,sha(p),old,actual));diff.append((p,old,actual))
    if actual is None:self.refs[name].pop(p,None)
    else:self.refs[name][p]=actual
  self.states[name]=(body,after,reg);self.epoch_count+=after[0]-before[0];self.current()
  return dict(owner=name,before=before,after=after,closure_count=len(closure),relevant_count=len(touched),changes=[(sha(p),old,new) for p,old,new in diff],valid=dict(self.valid),source_change=change.operations)
 def validity(self):self.current();return dict(self.valid)
 def footprint(self):return sum(len(encode((p,h))) for ref in self.refs.values() for p,h in ref.items())

def snapshot(items):return {name:inventory(body,reg) for name,body,reg in items}
def full_valid(items,base):
 # Strong no-cache source comparator: exact current complete relevant key universe
 # and every source proof, ignoring unrelated epoch changes but not relevant ABA.
 current=snapshot(items);valid={f:True for f in FACTORS}
 for name,body,reg in items:
  original=base[name];now=current[name]
  for p in original.keys()|now.keys():
   if original.get(p)!=now.get(p):valid[factor(p,reg)]=False
 return valid

def descriptor_roster(body,reg,scope,clock,preds,f):
 # Exact trusted source incidence not caller-provided descriptor subset.
 g=body.gate;role_roster={r for pred in preds for r in body.owner.roles[pred]};context_roster={p[1] for p,v in g.incidence.postings.items() if v and p[0]==scope and p[2]==clock and p[3] in preds};roster=role_roster if f=='role' else context_roster
 actual={p[5] for p,v in g.incidence.postings.items() if v and p[:4]==(*reg,f+'-descriptor') and p[4]=='descriptor-id'}
 # Source schema roster includes current typed content contexts and roles; extras
 # descriptor-only identities are possible competitors too, never ignored.
 return roster|actual

def query(body,reg,scope,clock,preds,row,policy,valid):
 body._source_ready();st=body._state();f=row['factor'];out=dict(version='purple.expert-lineage.v1',owner=body._namespace(),state=st,factor=f,policy_sha=sha(policy),marker_pins=row['pins'],source_authority=False,execution_permitted=False)
 def stop(s):return out|dict(status=s,winner=None)
 if not valid[f]:return stop('support_invalidated')
 if st[1] is None:return stop('memory_pending')
 k=row['key'];require(k[:3]==reg and k[3:5]==(f+'-input',IROLES[0]) and k[6]==IROLES[1],'marker type')
 marker=full(body.owner,k)
 if marker.evidence.status!='observed' or marker.evidence.pins!=row['pins'] or marker.paired.rows!=row['field'].rows:return stop('unqualified_marker')
 roster=descriptor_roster(body,reg,scope,clock,preds,f);banks={};proof=[]
 for ident in sorted(roster):
  key=descriptor_key(reg,f,ident);a=full(body.owner,key);proof.append((ident,a.evidence.status,a.evidence.pins,sha(a.paired.rows)))
  if a.evidence.status!='observed' or a.paired.mask!=sum(1<<j for j in FACETS) or a.conflict_mask or a.insufficient_mask:return stop('unbounded_descriptor_competitor')|dict(descriptor_proof=tuple(proof))
  banks[ident]=(a.paired,a.evidence.pins)
 spec=policy['modes']['dual'][f];rs=[score(banks,marker.paired,w,Policy(**spec['policy'])) for w in spec['weights']];ids={r.winner for r in rs if r.winner is not None};winner=next(iter(ids)) if len(ids)==1 else None;body._source_ready();require(body._state()==st,'query source changed')
 return out|dict(status='candidate_only' if winner else 'expert_disagreement' if len(ids)>1 else 'no_qualified_expert',winner=winner,roster=tuple(sorted(roster)),descriptor_proof=tuple(proof),expert_winners=tuple(r.winner for r in rs))
