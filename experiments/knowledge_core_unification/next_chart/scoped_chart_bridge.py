"""Detached current-evidence chart bridge. No native writes or inferred authority.
Coordinates, source IDs/groups and roles are supplied evidence, not authentication.
Uses the existing Measurements mutation API; direct internal dictionary edits and
concurrent mutation are outside this explicit quiescent contract.
"""
from dataclasses import replace
from collections import defaultdict
import struct
import numpy as np
from chart_bridge import ChartBridge,Measurement,Measurements
from scoped_charts import ScopedCharts

def _typed_record(r,key):
 if not isinstance(r,Measurement) or (r.category,r.context,r.partner)!=key or any(type(v)is not int or v<0 for v in key) or any(type(v)is not str or not v for v in (r.event_id,r.group)) or type(r.value) not in (int,float) or not np.isfinite(r.value) or abs(r.value)>1e6 or r.stage not in ('fit','val','cal'):raise ValueError('malformed current measurement')
 return (key,r.stage,r.event_id,r.group,type(r.value).__name__,struct.pack('!d',float(r.value)))

def inventory(m,categories,c,k):
 """Complete current membership, not old dependency subset. Empty removed rows ignored."""
 out={i:[] for i in categories};group_stages=defaultdict(set);events=set()
 for key,rows in m.rows.items():
  if type(key)is not tuple or len(key)!=3 or any(type(v)is not int for v in key):raise ValueError('malformed coordinate key')
  if key[0] not in out or not rows:continue
  if key[1]<0 or key[1]>=c or key[2]<0 or key[2]>=k:raise ValueError('out-of-chart measurement')
  for r in rows:
   rec=_typed_record(r,key)
   if r.event_id in events or r.event_id in m.revoked or m.events.get(r.event_id) is not r:raise ValueError('duplicate/inactive measurement')
   events.add(r.event_id);out[key[0]].append(rec);group_stages[r.group].add(r.stage)
 return {i:tuple(sorted(v)) for i,v in out.items()},group_stages

def groups(snapshot):return {r[3] for r in snapshot}
def stage(snapshot,j,st):return tuple(r for r in snapshot if r[0][1]==j and r[1]==st)
def affected(old,new,base_choices):
 c=len(base_choices);dirty=set();shared_fit=False
 for j in range(c):
  for st in ('fit','val','cal'):
   if stage(old,j,st)!=stage(new,j,st):
    dirty.add(j)
    if st=='fit' and base_choices[j]=='shared':shared_fit=True
 if shared_fit:dirty.update(j for j,v in enumerate(base_choices) if v=='shared')
 return frozenset(dirty)

class ScopedChartBridge(ChartBridge):
 """Same actual core role query, separate current-evidence dependency authority.
 Old base fit/selection/cal jointly depends on shared chart; any changed base
 evidence refuses the entire old chart and its extensions until a fresh fit.
 New category local-only context changes invalidate that context; shared-fit
 changes invalidate pooled shared scopes of that category. Other admitted
 categories unchanged unless actual provenance group independence is broken.
 """
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs);self._base={};self._extensions={};self._checked_epoch=-1;self._status=None
 def _capture(self,categories):
  return inventory(self.measurements,categories,self.state.c,self.state.k)
 def _invalidate_cache(self):self._checked_epoch=-1;self._status=None
 def fit(self,n,c,k):
  if self.state is not None:raise ValueError('base refit is a new bridge, not an implicit rebind')
  current,gs=inventory(self.measurements,set(range(n)),c,k)
  if any(len(x)>1 for x in gs.values()):raise ValueError('source group split leakage')
  xs,deps=self.measurements.dataset(set(range(n)));state=ScopedCharts.fit(n,c,k,self.parents[:n],*xs,self.seed)
  self.state=state;self._base=current;self._extensions={};self._invalidate_cache()
 def _audit(self):
  if self.state is None:return False,{},{}
  if self._checked_epoch==self.measurements.epoch and self._status is not None:return self._status
  base_ok=False;dirty={i:set(range(self.state.c))for i in self._extensions};current={}
  try:
   base,gs=self._capture(set(self._base));base_ok=base==self._base and not any(len(x)>1 for x in gs.values());current.update(base)
   ext,extgs=self._capture(set(self._extensions));current.update(ext)
   if base_ok:
    dirty={i:set(affected(old,ext[i],self.state.choices))for i,old in self._extensions.items()}
    # Any group reused across admitted category families invalidates all
    # affected extension scopes; old shared base remains pinned and unchanged.
    bgroup=set().union(*(groups(x)for x in base.values()));uses=defaultdict(set)
    for i,rs in ext.items():
     for g in groups(rs):uses[g].add(i)
    for g,ids in uses.items():
     if g in bgroup or len(ids)>1:
      for i in ids:dirty[i].update(range(self.state.c))
    for i,rs in ext.items():
     by=defaultdict(set)
     for r in rs:by[r[3]].add(r[1])
     if any(len(x)>1 for x in by.values()):dirty[i].update(range(self.state.c))
  except (ValueError,TypeError,KeyError):
   # Malformed current inventory means no current execution claim. Under
   # ordinary API mutations this is exceptional, not a row-level shortcut.
   base_ok=False
  self._checked_epoch=self.measurements.epoch;self._status=(base_ok,{i:frozenset(x)for i,x in dirty.items()},current);return self._status
 def stale_for(self,category,context):
  ok,dirty,_=self._audit()
  return not ok or (category in dirty and context in dirty[category])
 def _qualified_new(self,category,replace_existing=False):
  ok,dirty,current=self._audit()
  if not ok:raise ValueError('stale base evidence')
  if not replace_existing and any(dirty.values()):raise ValueError('stale previous extension evidence')
  cur,gs=self._capture({category});snapshot=cur[category]
  if any(len(x)>1 for x in gs.values()):raise ValueError('source group split leakage')
  other=set().union(*(groups(v)for i,v in current.items()if i!=category))
  if other&groups(snapshot):raise ValueError('extension reuses admitted provenance group')
  xs,deps=self.measurements.dataset({category})
  return xs,snapshot
 def extend(self,category):
  if self.state is None or type(category)is not int or category!=self.state.n+len(self.state.extensions) or category>=len(self.parents):raise ValueError('new category identity')
  xs,snapshot=self._qualified_new(category);new=self.state.extend(category,self.parents[category],*xs);self.state=new;self._extensions[category]=snapshot;self._invalidate_cache()
 def revise_extension(self,category):
  """Explicit reassessment; no implicit rewriting from stale read. Different
  source witnesses must already be present in Measurements via add/revoke.
  The old state and every unaffected category stay immutable.
  """
  if type(category)is not int or category not in self._extensions:raise ValueError('unknown extension')
  xs,snapshot=self._qualified_new(category,replace_existing=True);old_snapshot=self._extensions[category];changed=affected(old_snapshot,snapshot,self.state.choices)
  if not changed:return self.state
  old=self.state;i=category-old.n;prefix=replace(old,extensions=old.extensions[:i],witness_keys=frozenset(x for x in old.witness_keys if x[0]<category));candidate=prefix.extend(category,self.parents[category],*xs);new_e=candidate.extensions[-1];previous=old.extensions[i]
  for j in range(old.c):
   if j not in changed:
    if previous.choices[j]!=new_e.choices[j] or previous.widths[j]!=new_e.widths[j] or not np.array_equal(previous.local[j],new_e.local[j]) or (old.choices[j]=='shared' and not np.array_equal(previous.shared,new_e.shared)):raise ValueError('unexpected unaffected chart change')
  # Replace only the explicitly reassessed extension. Unaffected numerical
  # coordinates are retained as the exact previous immutable arrays.
  new_e=replace(new_e,local=tuple(new_e.local[j] if j in changed else previous.local[j] for j in range(old.c)),shared=new_e.shared if any(old.choices[j]=='shared' for j in changed)else previous.shared)
  keys=frozenset(x for x in old.witness_keys if x[0]!=category)|frozenset(x for x in candidate.witness_keys if x[0]==category)
  new=replace(old,extensions=old.extensions[:i]+(new_e,)+old.extensions[i+1:],witness_keys=keys)
  if new.base_digest()!=old.base_digest():raise ValueError('base mutation')
  self.state=new;self._extensions[category]=snapshot;self._invalidate_cache();return new
 def predict(self,scope,cues,target_role,partner_identity):
  original=self.core.query(scope,cues,target_role)
  if original.status!='observed':return dict(status='UNKNOWN',reason=original.status)
  if not any(c.role=='attribute' and c.identity==partner_identity for c in cues):return dict(status='UNKNOWN',reason='partner_not_observed_in_query')
  try:row=(self.categories[original.identity],self.scopes[scope],self.partners[partner_identity])
  except KeyError:return dict(status='UNKNOWN',reason='unmapped_coordinate')
  if self.state is None or self.stale_for(row[0],row[1]):return dict(status='UNKNOWN',reason='stale_chart_evidence')
  result=self.state.predict(row)
  return dict(**result,grounded_category=original.identity,source_proof=original.proof,execution_permitted=False)
