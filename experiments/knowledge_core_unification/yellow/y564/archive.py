"""Actual Y558 prefix/Y562 residual ledger replay and detached budget stress.
No native ticks, no actual ledger modification, no raw source publication.
"""
import argparse,json,math
from pathlib import Path
from hashlib import sha256
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y558.audit import audit,tree
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,validate,remaining,finish
from experiments.knowledge_core_unification.yellow.y562.residual_plan import build_residual
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y564.frontier import search,solve_current,detached_plan,objective,preference,Q,pair,unpair,digest,require
from test_frontier import oracle
SEEDS=(28341,28343,28347)
FRACTIONS=(F(3,4),F(1,2),F(1,4),F(1,8))

def check_choice(c,h,seen,gains,safe,scale,budget,ticks,active_cap,*,admitted):
 pending=(h>0)&~seen;active=tuple(map(int,np.flatnonzero(pending.any(1))));whole=[];cost=0;ks=[]
 for z,bins in enumerate(c['bins']):
  ks.append(len(bins))
  if bins:require(safe[z],'no hypothetical unsafe zone placement')
  gg=sorted(gains[z],reverse=True)
  for ids in bins:
   require(ids==sorted(set(ids)) and all(c['facet_zone'][i]==z for i in ids),'same intact residual facet zone')
   vv=[float(h[i,j]) for i in ids for j in range(4) if pending[i,j]]
   require(0<len(vv)<=len(gg),'actual unequal afferent capacity')
   for v,k in zip(vv,gg):
    raw=scale*v/k;u=max(1,round(raw*Q));require(raw>0 and u<=2**24,'independent represented Q22 branch value');cost+=u
   whole.extend(ids)
 lower=max(max(ks),(sum(ks)+active_cap-1)//active_cap)
 require(sorted(whole)==list(active) and len(whole)==len(set(whole)) and c['mass_units']==cost and c['lower_ticks']==lower and c['total_events']==sum(ks),'independent exact residual candidate cost/support')
 if admitted:require(F(cost,Q)<=budget and lower<=ticks,'detached admitted remaining exact budget and time lower bound')
 return cost
def check_front(r,h,seen,gains,safe,scale,budget,ticks,ac):
 require(r['frontier_complete'],'actual small archive frontier must be exact')
 # Independent all-assignment/all-partition oracle only on actual bounded
 # small residuals. The oracle uses Python round vs solver np.rint.
 expected=oracle(h,seen,gains,safe,scale,ac)
 require({objective(c):preference(c) for c in r['frontier']}==expected,'actual independent exhaustive Pareto and deterministic preference')
 for c in r['frontier']:check_choice(c,h,seen,gains,safe,scale,budget,ticks,ac,admitted=False)
 if r['selected'] is not None:check_choice(r['selected'],h,seen,gains,safe,scale,budget,ticks,ac,admitted=True)
 return len(expected)

def review(path):
 a=audit(path);doc=json.loads(path.read_bytes());seed=doc['seed'];w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);tt=[tree(t) for t in doc['trees']];caps=tuple(doc['capacities']);gains=tuple(tuple(v[2] for v in valid(t)) for t in tt)
 out=dict(seed=seed,archive_sha=a['raw_sha'],sources=[],added_native_ticks=0)
 for s in doc['sources']:
  name=s['source'];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));original=q.packet.payload;h=q.packet.h();g=choose(h>0,caps,(True,)*4,active_cap=2);cs,p=build(q,m,g,tt)
  require(p.identity==s['plan']['identity'],'actual original source plan');v=s['arms']['correct'];l=begin(q,m,v['start'][0],p.budget,p.scale);rows=[r['receipt'] for r in v['records']]
  full=append_epoch(q,m,l,g,p,rows);f=finish(q,m,full);require(f['max_error']==v['field']['max_error'] and len(rows)==f['ticks'],'actual full source prefix replay')
  row=dict(source=name,source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,exact_full_archive=True,committed=len(rows),full_error=f['max_error'],prefixes=[]);out['sources'].append(row)
  for n in range(1,len(rows)):
   partial=append_epoch(q,m,l,g,p,rows[:n]);values,seen=validate(q,m,partial);require(not np.array_equal(seen,h>0),'actual proper prefix')
   pending=np.flatnonzero(((h>0)&~seen).any(axis=1));blocked=tuple(sorted({g.facet_zone[i] for i in pending}));budget=unpair(partial.budget)-unpair(partial.spent);ticks=partial.start_tick+partial.max_ticks-partial.next_tick+1
   for z in blocked:
    safe=tuple(i!=z for i in range(4));old=remaining(q,m,partial,caps,safe)
    oldstatus=old['status'];pp=None;cc=None
    if oldstatus=='mapped_residual':
     try:cc,pp=build_residual(q,m,partial,old['geometry'],tt)
     except ValueError:oldstatus='remaining_dose_refusal'
     else:oldstatus='detached_residual_feasible'
    witness=solve_current(q,m,partial,tt,safe);r=witness['result'];k=check_front(r,h,seen,gains,safe,partial.scale,budget,ticks,2)
    if pp is not None:
     require(r['status']=='baseline_feasible' and r['selected']['geometry_sha']==old['geometry'].identity and F(r['selected']['mass_units'],Q)==unpair(pp.nominal),'exact unchanged original natural-budget admission')
     d=detached_plan(q,m,partial,tt,safe,witness);require(d['plan']==pp and d['codecs']==cc and d['physical_authority'] is False,'exact original structural residual plan preserved')
    if r['selected'] is not None and r['status']=='alternate_detached_feasible':
     d=detached_plan(q,m,partial,tt,safe,witness);require(d['existing_y562_append_permission'] is False,'alternate not old epoch permission')
    best=min(r['frontier'],key=lambda x:x['mass_units']) if r['frontier'] else None;base=r['baseline'];same=min((v for v in r['frontier'] if base and v['lower_ticks']<=base['lower_ticks'] and v['total_events']<=base['total_events']),key=lambda x:x['mass_units'],default=None);rr=dict(prefix_ticks=n,blocked_zone=z,residual_facets=len(pending),residual_coords=int(((h>0)&~seen).sum()),actual_spent=partial.spent,actual_remaining_budget=pair(budget),remaining_ticks=ticks,old_status=oldstatus,new_status=r['status'],frontier_size=k,work=r['work'],baseline_units=base['mass_units'] if base else None,baseline_lower=base['lower_ticks'] if base else None,baseline_events=base['total_events'] if base else None,cheapest_units=best['mass_units'] if best else None,cheapest_lower=best['lower_ticks'] if best else None,cheapest_events=best['total_events'] if best else None,same_bound_units=same['mass_units'] if same else None,stress=[])
    tests=[(f'{frac.numerator}/{frac.denominator}_actual_remaining',budget*frac) for frac in FRACTIONS]
    if base and base['mass_units']>0:tests.append(('diagnostic_baseline_minus_one_quantum',F(base['mass_units']-1,Q)))
    for label,b in tests:
     # Hypothetical budget on current actual validated h/seen/scale; no
     # alteration/resealing of original ledger or claim of admitted epoch.
     rr0=search(h,seen,gains,safe,partial.scale,b,ticks,active_cap=2)
     require(rr0['frontier_complete'] and digest(rr0['frontier'])==digest(r['frontier']) and digest(rr0['baseline'])==digest(base),'budget-independent exact Pareto and baseline mapping')
     sel=rr0['selected']
     if sel:check_choice(sel,h,seen,gains,safe,partial.scale,b,ticks,2,admitted=True)
     rr['stress'].append(dict(label=label,hypothetical_remaining=pair(b),status=rr0['status'],baseline_feasible=base is not None and F(base['mass_units'],Q)<=b and base['lower_ticks']<=ticks,selected_units=sel['mass_units'] if sel else None,selected_lower=sel['lower_ticks'] if sel else None,selected_events=sel['total_events'] if sel else None,selected_sha=digest(sel) if sel else None,physical_authority=False))
    require(np.array_equal(validate(q,m,partial)[0],values) and q.validate(m).payload==original,'original prefix ledger and h bytes unchanged');row['prefixes'].append(rr)
 return out
def main():
 p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[review(a.directory/f'{s}.json') for s in SEEDS];panels=[p for r in rows for s in r['sources'] for p in s['prefixes']];stress=[v for p in panels for v in p['stress']]
 def counts(v):
  from collections import Counter
  return dict(Counter(x['status'] for x in v))
 out=dict(added_native_ticks=0,actual_panels=len(panels),actual_status=counts([dict(status=p['new_status']) for p in panels]),actual_cheaper_frontier=sum(p['cheapest_units'] is not None and p['baseline_units'] is not None and p['cheapest_units']<p['baseline_units'] for p in panels),max_saving_fraction=max((1-p['cheapest_units']/p['baseline_units'] for p in panels if p['cheapest_units'] is not None and p['baseline_units']),default=0),same_bound_cheaper=sum(p['same_bound_units'] is not None and p['baseline_units'] is not None and p['same_bound_units']<p['baseline_units'] for p in panels),max_same_bound_saving=max((1-p['same_bound_units']/p['baseline_units'] for p in panels if p['same_bound_units'] is not None and p['baseline_units']),default=0),stress_panels=len(stress),stress_status=counts(stress),stress_by_label={k:counts([v for v in stress if v['label']==k]) for k in sorted({v['label'] for v in stress})},archives=rows)
 a.out.write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='archives'}))
if __name__=='__main__':main()
