"""Actual original current-root same-fact alternative geometry oracle.
No alternate native tick, new g selection or original ledger reset."""
import argparse,json,hashlib,sys
from pathlib import Path
from dataclasses import asdict
from collections import Counter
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
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,validate
from experiments.knowledge_core_unification.yellow.y564.frontier import detached_plan as old_detached_plan
from experiments.knowledge_core_unification.yellow.y585.epoch import replay_residual
from experiments.knowledge_core_unification.yellow.y584.audit import audit as audit_y584
from experiments.knowledge_core_unification.yellow.y585.audit import audit as audit_y585
from experiments.knowledge_core_unification.yellow.y485.online import digest
from .frontier import solve_current,need,canonical_sig,sig_coords
from .plan import _build_verified
BASE=(28501,28503,28507);TIGHT=(28511,28513,28517)
def one_panel(q,m,l,tt,p,s,zones,offs,cc,row):
 ss=tuple(row['selected'] or ());rc=row['receipt'];need(l.next_tick==s.next_tick==rc['decision']['tick'],'actual current absolute scope')
 if not ss:
  need(not any(rc['qualified']),'actual no-dose shadow');return None
 need(all(rc['qualified'][z]==(z in ss) for z in range(4)),'actual original selected fully qualified same facts')
 safe=safety(row['pre_chemistry']);need(list(safe)==row['safe'],'actual current native chemistry safe mask')
 route=tuple(row['shadow']['raw']['receipt']['frame']['active']);need(set(ss)<=set(route),'actual current original native route')
 w=solve_current(q,m,l,tt,safe,route,p,s,zones,offs,cc,ss,row['pre_sha'],row['snapshot_sha'],explicit=True);r=w['result'];ref=w['reference'];counts=Counter();current_mass=[];residual_mass=[];same_batch_mass=[]
 if r['complete']:
  for region in r['region']:
   for c in region['feasible_frontier']:
    # Independently build every feasible nondominated structural plan
    # from actual local native maps, including same-reference control.
    built=_build_verified(q,m,l,tt,w,c['sha']);need(sig_coords(canonical_sig(built['signature']))==sig_coords(canonical_sig(ref['reference_signature'])),'exact same original requested positive coordinates across candidates')
    counts['built_feasible_plans']+=1
    from .frontier import sig_assignment
    if sig_assignment(c['current_signature'])!=sig_assignment(ref['reference_signature']):
     counts['zone_changed_plans']+=1;current_mass.append(c['current_mass_units']);residual_mass.append(c['mass_units'])
     if c['same_reference_batch_count']:counts['same_batch_zone_changed_plans']+=1;same_batch_mass.append(c['current_mass_units'])
 # Actual reference selected target nominal mass exact vs actual consumed.
 actual=sum((F(*v['mass']) for v in rc['deliveries'] if v is not None),F(0));need(actual*2**22==ref['reference_mass_units'],'actual original fully qualified represented current mass')
 v,seen=validate(q,m,l)
 return dict(tick=l.next_tick,root_sha=row['snapshot_sha'],witness_sha=w['sha'],ledger_seal=l.seal,old_measured_coords=int(seen.sum()),requested_facets=len(ref['requested']),requested_coordinates=len(sig_coords(canonical_sig(ref['reference_signature']))),reference_batch_count=ref['reference_batch_count'],reference_mass_units=ref['reference_mass_units'],remaining_units=r['remaining_units'],remaining_ticks=r['remaining_ticks'],complete_search=r['complete'],search_reason=r['reason'],assignment_states=r['assignment_states'],work=sum(r['work'].values()),feasible_signatures=r['feasible_signatures'],distinct_feasible_signatures=r['distinct_feasible_signatures'],zone_changed_feasible_signatures=r['zone_changed_feasible_signatures'],same_batch_zone_changed_signatures=r['same_batch_zone_changed_signatures'],reference_signature_feasible=r['reference_signature_feasible'],built_feasible_plans=counts['built_feasible_plans'],zone_changed_plans=counts['zone_changed_plans'],same_batch_zone_changed_plans=counts['same_batch_zone_changed_plans'],zone_changed_current_mass_range=[min(current_mass),max(current_mass)] if current_mass else None,zone_changed_residual_mass_range=[min(residual_mass),max(residual_mass)] if residual_mass else None,same_batch_zone_changed_current_mass_range=[min(same_batch_mass),max(same_batch_mass)] if same_batch_mass else None,physical_authority=False)
def base_owner(path):
 b=path.read_bytes();doc=json.loads(b);seed=doc['seed'];need(seed in BASE and doc['status']=='complete','actual original Y584 fixed owner')
 prior=audit_y584(path);need(prior['raw_sha']==hashlib.sha256(b).hexdigest() and prior['matched_prefix']['identical_trajectory'],'independent original native audit')
 w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);q=QualifiedPacket.issue(m,(*HOME,'sense','agent','held-1','patient'));src=doc['source'];tt=[tree(t) for t in doc['trees']];caps=tuple(len(valid(t)) for t in tt)
 g=choose(q.packet.h()>0,caps,safety(src['initial_chemistry']),active_cap=2);cc,p=build(q,m,g,tt);need(eq(asdict(p),src['plan']) and eq(asdict(g),src['g']) and q.packet.h_sha==src['h_sha'],'original actual source/geometry/map')
 start_tick=doc['rest_clock'][0];l0=begin(q,m,start_tick,p.budget,p.scale);s=start(p,start_tick);rows=[];panels=[];no=0
 for row in src['arms']['baseline_lex']['records']:
  l=append_epoch(q,m,l0,g,p,rows) if rows else l0;need(l.next_tick==s.next_tick and F(*l.spent)==F(*s.spent),'replayed immutable actual prefix global scope')
  u=one_panel(q,m,l,tt,p,s,g.facet_zone,g.facet_offset,cc,row)
  if u is None:no+=1
  else:panels.append(u)
  r=row['receipt'];s,rr=transition(p,s,r['decision'],r['deliveries'],r['frame'],r['readback']);need(eq(rr,r),'advance only actual original committed receipt');rows.append(r)
 final=append_epoch(q,m,l0,g,p,rows);need(np.array_equal(validate(q,m,final)[1],q.packet.h()>0),'actual original complete field')
 return dict(seed=seed,stratum='Y584_actual_double_budget',raw_sha=prior['raw_sha'],actual_groups=len(rows),no_requested_facts=no,panels=panels,original_global_budget=final.budget,original_final_spent=final.spent,physical_authority=False)
def tight_owner(path):
 b=path.read_bytes();doc=json.loads(b);seed=doc['seed'];need(seed in TIGHT and doc['status']=='complete','actual original Y585 fixed owner')
 prior=audit_y585(path);need(prior['raw_sha']==hashlib.sha256(b).hexdigest(),'independent original actual controlled-prefix residual audit')
 w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',doc['source'],'patient'));tt=[tree(t) for t in doc['trees']];caps=tuple(len(valid(t)) for t in tt)
 g=choose(q.packet.h()>0,caps,safety(doc['initial_chemistry']),active_cap=2);cc,p=build(q,m,g,tt,budget_multiple=1.);need(eq(asdict(p),doc['plan']) and p.budget==p.nominal and q.packet.h_sha==doc['h_sha'],'original exact one nominal budget')
 a=doc['arms']['frontier_remap'];need(a['status']=='qualified_support_assisted','actual original successful frontier continuation')
 prefix=[r['receipt'] for step in a['prefix']['steps'] for r in step['records']];start_tick=doc['rest_clock'][0];l0=begin(q,m,start_tick,p.budget,p.scale);l1=append_epoch(q,m,l0,g,p,prefix);need(eq(asdict(l1),a['prefix']['ledger']),'actual original measured prefix scope')
 safe0=safety(a['root']['chemistry']);oldw=a['witness'];d=old_detached_plan(q,m,l1,tt,safe0,oldw);pp=d['plan'];cc=d['codecs'];mp=oldw['result']['selected'];need(eq(asdict(pp),a['plan']) and eq(mp['facet_zone'],a['mapping']['facet_zone']) and eq(mp['facet_offset'],a['mapping']['facet_offset']),'actual original verified residual geometry')
 s=start(pp,l1.next_tick-1);rows=[];panels=[];no=0
 for row in a['continuation']['records']:
  l=replay_residual(q,m,l0.start_tick,l0.budget,l0.scale,[(g,p,prefix)],tt,safe0,oldw,rows) if rows else l1
  need(l.next_tick==s.next_tick and F(*l.spent)==F(*l1.spent)+F(*s.spent),'actual original prefix+residual absolute ledger')
  u=one_panel(q,m,l,tt,pp,s,mp['facet_zone'],mp['facet_offset'],cc,row)
  if u is None:no+=1
  else:panels.append(u)
  r=row['receipt'];s,rr=transition(pp,s,r['decision'],r['deliveries'],r['frame'],r['readback']);need(eq(rr,r),'advance only actual original alternate committed receipt');rows.append(r)
 final=replay_residual(q,m,l0.start_tick,l0.budget,l0.scale,[(g,p,prefix)],tt,safe0,oldw,rows);need(np.array_equal(validate(q,m,final)[1],q.packet.h()>0),'actual original tight successful field')
 return dict(seed=seed,stratum='Y585_actual_controlled_block_one_nominal_budget',raw_sha=prior['raw_sha'],actual_groups=len(rows),no_requested_facts=no,panels=panels,original_global_budget=final.budget,original_final_spent=final.spent,physical_authority=False)
def summarize(owners):
 t=Counter()
 for o in owners:
  t['owners']+=1;t['actual_groups']+=o['actual_groups'];t['no_requested_facts']+=o['no_requested_facts']
  for p in o['panels']:
   t['positive_requested_groups']+=1;t['complete_searches']+=int(p['complete_search']);t['unknown_searches']+=int(not p['complete_search'])
   if not p['complete_search']:continue
   t['feasible_signatures']+=p['feasible_signatures'];t['distinct_feasible_signatures']+=p['distinct_feasible_signatures'];t['zone_changed_feasible_signatures']+=p['zone_changed_feasible_signatures'];t['same_batch_zone_changed_signatures']+=p['same_batch_zone_changed_signatures'];t['groups_zone_alternative']+=int(p['zone_changed_feasible_signatures']>0);t['groups_same_batch_zone_alternative']+=int(p['same_batch_zone_changed_signatures']>0);t['groups_reference_signature_feasible']+=int(p['reference_signature_feasible']);t['built_feasible_plans']+=p['built_feasible_plans'];t['nonempty_prefix_groups']+=int(p['old_measured_coords']>0)
 for k in ('unknown_searches','zone_changed_feasible_signatures','same_batch_zone_changed_signatures','groups_zone_alternative','groups_same_batch_zone_alternative','groups_reference_signature_feasible'):t[k]+=0
 return dict(t)
def run(root):
 oo=[base_owner(root/'y584'/f'{s}.json') for s in BASE]+[tight_owner(root/'y585'/f'{s}.json') for s in TIGHT]
 out=dict(status='detached_same_facts_region_feasible_only',owners=oo,strata={k:summarize([o for o in oo if o['stratum']==k]) for k in sorted({o['stratum'] for o in oo})},totals=summarize(oo),additional_ticks=0,physical_authority=False,energy_authority=False,production_activation=False)
 return dict(out,sha=digest(out))
if __name__=='__main__':print(json.dumps(run(Path(sys.argv[1])),indent=2))
