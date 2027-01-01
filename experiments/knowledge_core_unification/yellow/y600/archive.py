"""Read-only actual Y584/Y585 original route chain replay via new per-current
suffix custody; count strict lower-current/no-increase-full-residual alternatives.
No alternate native ticks, no benefit extrapolation from nominal opportunity.
"""
import json,sys
from pathlib import Path
from dataclasses import asdict
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,transition
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,validate,finish
from experiments.knowledge_core_unification.yellow.y564.frontier import detached_plan as old_detached_plan
from experiments.knowledge_core_unification.yellow.y585.epoch import replay_residual
from experiments.knowledge_core_unification.yellow.y584.audit import audit as audit_y584
from experiments.knowledge_core_unification.yellow.y585.audit import audit as audit_y585
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpair
from experiments.knowledge_core_unification.yellow.y590.frontier import solve_current,need,canonical_sig,sig_coords
from .custody import suffix,advance
from .policy import eligible_region,reference_spec
BASE=(28501,28503,28507);TIGHT=(28511,28513,28517)

def same_ledger(q,m,a,b):
 va,sa=validate(q,m,a);vb,sb=validate(q,m,b);need(va.tobytes()==vb.tobytes() and sa.tobytes()==sb.tobytes() and a.next_tick==b.next_tick and a.start_tick==b.start_tick and a.h_sha==b.h_sha and a.source_pin==b.source_pin and a.budget==b.budget and a.spent==b.spent and a.scale==b.scale,'new per-current ledger equals independently replayed existing actual ledger (chain encoding differs only)')

def one(q,m,l,tt,p,s,cc,mp,row,arch):
 pre=suffix(q,m,l,tt,p,s,cc,mp);r=row['receipt'];ss=tuple(row['selected'] or ());safe=safety(row['pre_chemistry']);route=tuple(row['shadow']['raw']['receipt']['frame']['active']);cur=dict(owner_sha=row['pre_sha'],root_sha=row['snapshot_sha']);out=None
 if ss:
  ref=reference_spec(q,m,l,tt,p,s,cc,mp,ss,cur,safe,route);v=solve_current(q,m,l,tt,safe,route,p,s,mp['facet_zone'],mp['facet_offset'],cc,ss,cur['owner_sha'],cur['root_sha'],explicit=True);expected=next(x for x in arch['panels'] if x['tick']==l.next_tick)
  need(v['result']['complete']==expected['complete_search'] and v['result']['feasible_signatures']==expected['feasible_signatures'] and ref['current_mass_units']==expected['reference_mass_units'],'independent archived current exact geometry opportunity counts')
  nominal=unpair(pre['remaining_nominal'])*2**22;need(nominal.denominator==1,'exact native remaining nominal units');cs,why=eligible_region(v['result'],ref,int(nominal));count=len(cs or [])
  out=dict(tick=l.next_tick,previous_seen=int(validate(q,m,l)[1].sum()),asked_coords=ref['requested_coordinates'],current_mass_units=ref['current_mass_units'],full_pending_nominal_units=int(nominal),eligible_signature_count=count,unknown=why,eligible_current_masses=[c['current_mass_units'] for c in cs or []],eligible_full_pending_nominal=[c['mass_units'] for c in cs or []],physical_authority=False)
 after,ns,receipt=advance(q,m,l,tt,p,s,cc,mp,r,dict(owner_sha=cur['owner_sha'],root_sha=cur['root_sha'],tick=l.next_tick,action_sha=r['decision']['sha']),cur['owner_sha'],cur['root_sha'],route,safe,pre)
 need((receipt['full_requested'] and receipt['actual_added_count']==out['asked_coords']) if ss else receipt['actual_added_count']==0 and F(*receipt['actual_spent'])==0,'actual archive current qualified or neutral no-drive only')
 return after,ns,out

def run_owner(path,arch):
 d=json.loads(path.read_text());seed=d['seed'];base=seed in BASE;prior=(audit_y584(path) if base else audit_y585(path));need(prior['raw_sha']==arch['raw_sha'],'independent actual prior original archive scope')
 w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);q=QualifiedPacket.issue(m,(*HOME,'sense','agent','held-1' if base else d['source'],'patient'));tt=[tree(t) for t in d['trees']];caps=tuple(len(valid(t)) for t in tt);initial=d['source']['initial_chemistry'] if base else d['initial_chemistry'];g=choose(q.packet.h()>0,caps,safety(initial),active_cap=2);cc0,p0=build(q,m,g,tt,budget_multiple=2. if base else 1.);mp0=dict(facet_zone=g.facet_zone,facet_offset=g.facet_offset);l0=begin(q,m,d['rest_clock'][0],p0.budget,p0.scale)
 if base:
  l=l0;p,cc,mp=p0,cc0,mp0;s=start(p,l.next_tick-1);records=d['source']['arms']['baseline_lex']['records'];prefix=[];oldw=None
 else:
  a=d['arms']['frontier_remap'];prefix=[r['receipt'] for step in a['prefix']['steps'] for r in step['records']];l=append_epoch(q,m,l0,g,p0,prefix);need(eq(asdict(l),a['prefix']['ledger']),'actual initial measured prefix ledger');oldw=a['witness'];safe0=safety(a['root']['chemistry']);det=old_detached_plan(q,m,l,tt,safe0,oldw);p,cc=det['plan'],det['codecs'];mp=dict(facet_zone=oldw['result']['selected']['facet_zone'],facet_offset=oldw['result']['selected']['facet_offset']);s=start(p,l.next_tick-1);records=a['continuation']['records']
 rr=[];panels=[];neutral=0
 for row in records:
  l,s,out=one(q,m,l,tt,p,s,cc,mp,row,arch);rr.append(row['receipt']);gold=append_epoch(q,m,l0,g,p0,rr) if base else replay_residual(q,m,l0.start_tick,l0.budget,l0.scale,[(g,p0,prefix)],tt,safe0,oldw,rr);same_ledger(q,m,l,gold)
  if out is not None:panels.append(out)
  else:neutral+=1
 final=finish(q,m,l);return dict(seed=seed,archive_raw_sha=prior['raw_sha'],actual_groups=len(records),actual_qualified_groups=len(panels),actual_neutral_groups=neutral,prefix_ticks=len(prefix),complete=True,final_spent=l.spent,final_error=final['max_error'],panels=panels,physical_authority=False)

def run(raw_root,region_path):
 y=json.loads(region_path.read_text());oo=[run_owner(raw_root/('y584' if z['seed'] in BASE else 'y585')/f"{z['seed']}.json",z) for z in y['owners']];pp=[p for o in oo for p in o['panels']];out=dict(previous_actual_owners=len(oo),actual_groups=sum(o['actual_groups'] for o in oo),actual_qualified_groups=len(pp),actual_neutral_groups=sum(o['actual_neutral_groups'] for o in oo),actual_prior_prefix_ticks=sum(o['prefix_ticks'] for o in oo),replayed_complete=sum(o['complete'] for o in oo),strict_lower_current_no_higher_full_nominal_groups=sum(p['eligible_signature_count']>0 for p in pp),eligible_signatures=sum(p['eligible_signature_count'] for p in pp),bounded_unknown_groups=sum(p['unknown'] is not None for p in pp),owners=oo,additional_native_ticks=0,physical_authority=False);return dict(out,sha=digest(out))
if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
