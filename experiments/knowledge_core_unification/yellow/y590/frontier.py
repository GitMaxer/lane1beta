"""Bounded same-original-factual-set current residual geometry region.
Separate explicit candidate enumeration, no baseline replacement."""
from functools import lru_cache
from itertools import product
from fractions import Fraction as F
import math
import numpy as np
from experiments.knowledge_core_unification.yellow.y564.frontier import (Q,MAX_ASSIGNMENTS,MAX_FACETS,DEFAULT_WORK,Work,SearchLimit,validate_input,represented_units,bin_values,candidate,preference)
from experiments.knowledge_core_unification.yellow.y485.online import digest,pair,unpair,pack,unpack
from experiments.knowledge_core_unification.yellow.y562.epoch import validate
from experiments.knowledge_core_unification.yellow.y557.plan import verify
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y556.map import support_sha

def need(c,msg):
 if not c:raise ValueError(msg)
def stamp(v):return dict(v,sha=digest(v))
def body(v):
 need(v['sha']==digest({k:x for k,x in v.items() if k!='sha'}),'current detached witness SHA');return v
def _pin(v):return isinstance(v,str) and len(v)==64 and all(c in '0123456789abcdef' for c in v)
def canonical_sig(groups):
 return tuple((int(z),tuple(sorted(tuple(map(int,r)) for r in rows))) for z,rows in sorted(groups))
def sig_assignment(sig):return tuple(sorted((i,z) for z,rows in sig for i in {v[0] for v in rows}))
def sig_mass(sig):return sum(u for z,rows in sig for i,j,b,e,u in rows)
def sig_coords(sig):return {(i,j) for z,rows in sig for i,j,b,e,u in rows}
def validate_reference(h,pending,entries,safe,route,requested,sig,scale):
 need(requested==tuple(sorted(set(requested))) and requested and all(type(i) is int and 0<=i<64 and pending[i].any() for i in requested),'exact nonempty original pending whole-facet request')
 target={(i,j) for i in requested for j in range(4) if pending[i,j]};need(sig_coords(sig)==target and sum(len(r) for z,r in sig)==len(target),'reference exact same requested positive coordinates')
 need(len(sig)<=2 and len({z for z,r in sig})==len(sig) and all(z in route and safe[z] for z,r in sig),'actual current safe observed top2 reference')
 owners={}
 for z,rows in sig:
  lookup={(int(b),int(e)):float(g) for b,e,g in entries[z]};need(len(rows)<=len(lookup) and len({(b,e) for i,j,b,e,u in rows})==len(rows),'actual physical reference branch capacity')
  for i,j,b,e,u in rows:
   need((b,e) in lookup and represented_units([h[i,j]],[lookup[b,e]],scale)==(u,),'actual reference nominal represented coordinate gain')
   need(i not in owners or owners[i]==z,'reference never split original facet');owners[i]=z
 return True
def make_signature(h,pending,groups,entries,scale):
 out=[]
 for z,ids in enumerate(groups):
  if not ids:continue
  coords=[(i,j) for i in sorted(ids) for j in range(4) if pending[i,j]]
  g=entries[z];u=represented_units([h[i,j] for i,j in coords],[r[2] for r in g[:len(coords)]],scale)
  if u is None:return None
  rows=[(i,j,int(b),int(e),int(v)) for (i,j),(b,e,gain),v in zip(coords,g[:len(coords)],u,strict=True)];out.append((z,rows))
 return canonical_sig(out)
def reference_action(q,m,l,trees,safe,route,plan,state,facet_zone,facet_offset,codecs,selected,owner_sha,root_sha):
 """Actual reference nominal target from an existing verified current
 plan/cursor, not recomputed geometry; physical event authority external."""
 v,seen=validate(q,m,l);p=q.validate(m);h=p.h();pending=(h>0)&~seen
 need(_pin(owner_sha) and _pin(root_sha) and len(trees)==len(codecs)==4 and len(safe)==4 and all(type(x) is bool for x in safe) and 1<=len(route)<=2 and len(set(route))==len(route) and all(type(z) is int and 0<=z<4 for z in route),'actual current owner/route/safety')
 need(verify(plan) and plan.source_pin==l.source_pin and plan.h_sha==l.h_sha and plan.scale==l.scale and state.status=='running' and state.next_tick==l.next_tick and len(state.cursor)==4 and all(type(j) is int and 0<=j<=len(plan.batches[z]) for z,j in enumerate(state.cursor)),'actual reference plan/source/absolute clock')
 ss=tuple(selected);need(ss==tuple(sorted(set(ss))) and ss and set(ss)<=set(route) and all(safe[z] and state.cursor[z]<len(plan.batches[z]) for z in ss),'actual reference requested active safe subset')
 zones=tuple(facet_zone);offset=tuple(facet_offset);need(len(zones)==len(offset)==64 and len(set(zip(zones,offset)))==64 and all(type(z) is int and 0<=z<4 and type(j) is int and j%4==0 and 0<=j<=124 for z,j in zip(zones,offset)),'actual original whole-coordinate map')
 pos={(z,j+k):(i,k) for i,(z,j) in enumerate(zip(zones,offset,strict=True)) for k in range(4)}
 groups=[];records=[]
 for z in ss:
  c=codecs[z];need(c is not None,'actual reference positive codec');c.verify(trees[z]);need(plan.map_pins[z]==c.map_sha and tuple(plan.electrodes[z])==tuple(c.electrodes) and tuple(plan.gains[z])==tuple(c.gains),'actual original plan native codec')
  b=plan.batches[z][state.cursor[z]];raw=unpack(b.correct);rows=[]
  for pp,bb,e in zip(b.positions,b.branches,b.electrodes,strict=True):
   i,j=pos[z,pp];u=F(float(raw[e]))*Q;need(pending[i,j] and u.denominator==1 and u>0 and c.electrodes[bb]==e,'actual original pending physical coordinate')
   rows.append((i,j,c.actual_branches[bb],e,int(u)))
  groups.append((z,rows));records.append(dict(zone=z,batch_index=state.cursor[z],mass=b.mass))
 sig=canonical_sig(groups);requested=tuple(sorted({i for z,rows in sig for i,j,b,e,u in rows}));entries=tuple(valid(t) for t in trees)
 validate_reference(h,pending,entries,safe,route,requested,sig,l.scale)
 need(F(sig_mass(sig),Q)==sum((F(*r['mass']) for r in records),F(0)),'actual reference nominal current branch dose')
 return stamp(dict(owner_sha=owner_sha,root_sha=root_sha,tick=l.next_tick,source_pin=l.source_pin,h_sha=l.h_sha,ledger_seal=l.seal,reference_plan_sha=plan.identity,reference_mapping_sha=digest([zones,offset]),reference_state_chain=state.chain,requested=requested,reference_signature=sig,reference_mass_units=sig_mass(sig),reference_batch_count=len(ss),selected=ss,safe=tuple(safe),route=tuple(route),records=records,physical_authority=False))
def obj(c):return (c['forced_lower_ticks'],c['total_events'],c['mass_units'])
def key(c):return (*obj(c),preference(c))
def dominates(a,b):
 x=obj(a);y=obj(b);return all(v<=w for v,w in zip(x,y)) and any(v<w for v,w in zip(x,y))
def search(h,seen,entries,safe,route,scale,budget,ticks,requested,reference_sig,*,active_cap=2,cells=128,work_cap=DEFAULT_WORK,explicit=False):
 need(explicit is True,'explicit same-factual-set geometry experiment only; not Y585 default')
 need(all(len(v)==3 and type(v[0]) is int and type(v[1]) is int and type(v[2]) in (float,int) for row in entries for v in row),'explicit actual branch/electrode/gain types');es=tuple(tuple((b,e,float(g)) for b,e,g in row) for row in entries);n=len(es)
 need(n==4 and active_cap==2 and all(row==tuple(sorted(row,key=lambda r:(-r[2],r[0]))) and len({b for b,e,g in row})==len(row)==len({e for b,e,g in row}) and all(b>=0 and e>=0 and math.isfinite(g) and g>1e-6 for b,e,g in row) for row in es),'actual distinct positive native branch/electrode order')
 h,seen,pending,gs=validate_input(h,seen,tuple(tuple(g for b,e,g in row) for row in es),tuple(safe),scale,budget,ticks,active_cap,cells)
 req=tuple(requested);ref=canonical_sig(reference_sig);route=tuple(route);safe=tuple(safe);need(1<=len(route)<=active_cap and len(set(route))==len(route) and all(type(z) is int and 0<=z<n for z in route),'actual current observed native top2')
 validate_reference(h,pending,es,safe,route,req,ref,scale)
 hpin=digest(pack(h));active=tuple(map(int,np.flatnonzero(pending.any(axis=1))));future=tuple(i for i in active if i not in set(req));sz={i:int(pending[i].sum()) for i in active};slots=cells//4;available=(budget*Q);avail=available.numerator//available.denominator
 opts=[tuple(z for z in range(n) if safe[z] and len(gs[z])>=max(3,sz[i]) and (i not in req or z in route)) for i in active]
 work=Work(work_cap);states=math.prod(len(v) for v in opts)
 def finish(region,complete,reason):
  # Distinct geometry action alternatives only; no collapsed source facts.
  need(digest(pack(h))==hpin,'immutable h bytes')
  feasible=[x for x in region if x['feasible_frontier']]
  distinct=[x for x in feasible if x['current_signature']!=ref]
  zone=[x for x in distinct if x['current_requested_zone_assignment']!=sig_assignment(ref)]
  same=[x for x in zone if x['current_batch_count']==len(ref)]
  return stamp(dict(status='detached_region_complete' if complete else 'bounded_search_refusal',physical_authority=False,existing_y562_append_permission=False,existing_y585_append_permission=False,h_bytes_sha=hpin,seen_sha=digest(pack(seen)),pending_support_sha=support_sha(pending),scope_limit='same original factual coordinates current geometry candidates with feasible nominal residual continuation; no physical event authority',requested=req,active_pending=active,reference_signature=ref,reference_mass_units=sig_mass(ref),route=route,safe=safe,scale=float(scale),remaining_budget=pair(budget),remaining_units=avail,remaining_ticks=ticks,tree_entries=es,cells=cells,active_cap=active_cap,assignment_states=states,work=work.counts,work_cap=work.cap,complete=complete,reason=reason,region=region if complete else [],feasible_signatures=len(feasible) if complete else None,distinct_feasible_signatures=len(distinct) if complete else None,zone_changed_feasible_signatures=len(zone) if complete else None,same_batch_zone_changed_signatures=len(same) if complete else None,reference_signature_feasible=any(x['current_signature']==ref for x in feasible) if complete else None,selected=None))
 if any(not t for t in opts):return finish([],True,'no_safe_requested_or_residual_capacity')
 if len(active)>MAX_FACETS or states>MAX_ASSIGNMENTS:return finish([],False,'bounded_exact_assignment_limit')
 if ticks<=0:return finish([],True,'no_absolute_time_remaining')
 K=len(future);all_mask=(1<<K)-1
 @lru_cache(None)
 def ids(mask):return tuple(future[j] for j in range(K) if mask>>j&1)
 @lru_cache(None)
 def size(mask):return sum(sz[i] for i in ids(mask))
 try:
  binscost=[]
  for z,gg in enumerate(gs):
   d={}
   if safe[z] and len(gg)>=3:
    for mask in range(1,all_mask+1):
     work.step('bin_masks')
     if size(mask)<=len(gg):
      u=represented_units(bin_values(h,pending,ids(mask)),gg,scale)
      if u is not None:d[mask]=sum(u)
   binscost.append(d)
  @lru_cache(None)
  def local(z,mask):
   if not mask:return {0:(0,())}
   pivot=mask&-mask;rest=mask^pivot;sub=rest;out={}
   while True:
    work.step('local_dp');b=sub|pivot
    if b in binscost[z]:
     for k,(cost,parts) in local(z,mask^b).items():
      work.step('local_dp');v=(cost+binscost[z][b],(ids(b),)+parts);old=out.get(k+1)
      if old is None or v<old:out[k+1]=v
    if not sub:break
    sub=(sub-1)&rest
   return out
  by={}
  for a in product(*opts):
   work.step('assignments')
   if any(a.count(z)>slots for z in range(n)):continue
   owner=dict(zip(active,a,strict=True));cur=tuple(tuple(i for i in req if owner[i]==z) for z in range(n));used=tuple(z for z,t in enumerate(cur) if t)
   if len(used)>active_cap or any(sum(sz[i] for i in cur[z])>len(gs[z]) for z in used):continue
   sig=make_signature(h,pending,cur,es,scale)
   if sig is None:continue
   current_mass=sig_mass(sig);masks=[sum(1<<j for j,i in enumerate(future) if owner[i]==z) for z in range(n)]
   ls=[tuple(sorted(local(z,mask).items())) for z,mask in enumerate(masks)]
   if any(not t for t in ls):continue
   dd=by.setdefault(sig,{})
   for combo in product(*ls):
    work.step('combinations');k=tuple(v[0] for v in combo);future_mass=sum(v[1][0] for v in combo);mass=current_mass+future_mass
    lower=1+max(max(k),(sum(k)+active_cap-1)//active_cap);events=len(used)+sum(k);index=(lower,events)
    old=dd.get(index)
    if old is not None and mass>old['mass_units']:continue
    bins=tuple(((cur[z],) if cur[z] else ())+combo[z][1][1] for z in range(n));c=candidate(active,a,bins,h,pending,gs,scale,active_cap,cells,origin='explicit_same_facts_current_geometry')
    need(c is not None and c['mass_units']==mass and c['total_events']==events,'independent exact full residual represented mass')
    c.update(current_signature=sig,current_subset=used,current_batch_count=len(used),current_mass_units=current_mass,future_mass_units=future_mass,forced_lower_ticks=lower,future_demands=k,requested=req,current_requested_zone_assignment=sig_assignment(sig),same_reference_batch_count=len(used)==len(ref),same_reference_signature=sig==ref)
    if old is not None and mass==old['mass_units'] and preference(c)>=preference(old):continue
    c['sha']=digest(c);dd[index]=c
  region=[]
  for sig,vals in sorted(by.items()):
   allc=list(vals.values());front=sorted((c for c in allc if not any(dominates(o,c) for o in allc)),key=key)
   feasible=[c for c in front if c['mass_units']<=avail and c['forced_lower_ticks']<=ticks]
   region.append(dict(current_signature=sig,current_requested_zone_assignment=sig_assignment(sig),current_batch_count=len(sig),current_mass_units=sig_mass(sig),frontier=front,feasible_frontier=feasible))
  return finish(region,True,None)
 except SearchLimit as ex:return finish([],False,str(ex))
def solve_current(q,m,l,trees,safe,route,plan,state,facet_zone,facet_offset,codecs,selected,owner_sha,root_sha,*,work_cap=DEFAULT_WORK,explicit=False):
 _,seen=validate(q,m,l);p=q.validate(m);payload=p.payload
 ref=reference_action(q,m,l,trees,safe,route,plan,state,facet_zone,facet_offset,codecs,selected,owner_sha,root_sha)
 r=search(p.h(),seen,tuple(valid(t) for t in trees),safe,route,l.scale,unpair(l.budget)-unpair(l.spent),l.start_tick+l.max_ticks-l.next_tick+1,ref['requested'],ref['reference_signature'],work_cap=work_cap,explicit=explicit)
 need(q.validate(m).payload==payload,'factual source h unchanged')
 return stamp(dict(scope=dict(source_pin=p.source_pin,h_sha=p.h_sha,ledger_chain=l.chain,ledger_seal=l.seal,owner_sha=owner_sha,root_sha=root_sha,tick=l.next_tick,tree_pins=[BranchCodec.pin(t) for t in trees]),reference=ref,result=r,physical_authority=False,existing_y562_append_permission=False,existing_y585_append_permission=False))
