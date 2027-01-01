"""Independent no-cache journal history comparator; no duplicate source fields."""
from collections import Counter,defaultdict
from experiments.knowledge_core_unification.hkb.contract import Observation,require
from experiments.knowledge_core_unification.hkb.body import _id
from lineage import factor,full_valid
from factor import FACTORS

def history_invalid(body,reg,start):
 body._source_ready();st=body._state();active={};events=defaultdict(set);invalid=set()
 def mark(e):
  for sid in events.get(e,()):
   invalid.update(active[sid][1])
 for i,(op,raw) in enumerate(body.owner._journal):
  if op=='write':
   row=Observation.parse(raw,body.owner.parameters);sid=row.source;e=_id(row.scope,row.event);fs={factor(p,reg) for p in body.owner._keys(row)}-{None};old=active.get(sid)
   if i>=start:
    mark(e);invalid.update(fs)
    if old:mark(old[0]);invalid.update(old[1])
   if old:
    events[old[0]].remove(sid)
    if not events[old[0]]:del events[old[0]]
   active[sid]=(e,fs);events[e].add(sid)
   if i>=start:mark(e)
  elif op=='revoke':
   sid=raw[0];old=active[sid]
   if i>=start:mark(old[0]);invalid.update(old[1])
   events[old[0]].remove(sid)
   if not events[old[0]]:del events[old[0]]
   del active[sid]
  else:raise ValueError('unknown journal op')
 require(set(active)==set(body.owner._active),'journal incomplete actual source inventory');require(body._state()==st,'source changed during replay');return invalid

def verify_direct_inventory(body,reg):
 # Strong independent active source incidence reconstruction; no trust in
 # capability-maintained key set or derived posting counts for equality.
 body._source_ready();st=body._state();post=defaultdict(Counter)
 for pin,row in body.owner._active.values():
  require(body.owner._atlas.current(body.owner._owner,pin),'stale live source');e=_id(row.scope,row.event)
  for p in body.owner._keys(row):
   if factor(p,reg):post[p][e]+=1
 expected={p:dict(v) for p,v in body.gate.incidence.postings.items() if v and factor(p,reg)};require({p:dict(v) for p,v in post.items()}==expected,'direct active inventory mismatch');require(body._state()==st,'source changed');return len(post)

def exact_sticky(items,base,starts):
 valid=full_valid(items,base)
 for name,b,reg in items:
  verify_direct_inventory(b,reg)
  for f in history_invalid(b,reg,starts[name]):valid[f]=False
 return valid
