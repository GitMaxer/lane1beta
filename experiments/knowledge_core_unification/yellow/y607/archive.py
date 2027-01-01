"""Read-only actual Y600 no-reference groups: the reference trajectories are
primary denominator; dynamic duplicate/changed-root trajectories separately.
No alternate rescue native tick and no physical efficacy extrapolation.
"""
import sys,json
from pathlib import Path
from dataclasses import asdict
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,events
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,validate
from experiments.knowledge_core_unification.yellow.y564.frontier import detached_plan as initial_plan
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y590.frontier import need
from experiments.knowledge_core_unification.yellow.y600.audit import audit as audit_y600
from experiments.knowledge_core_unification.yellow.y600.custody import suffix,advance
from experiments.knowledge_core_unification.yellow.y600.policy import reference_spec,alternatives,select_reference,select_dynamic
from experiments.knowledge_core_unification.yellow.y600.observe import stock_proof
from .rescue import build_rescue,structural_choices
SEEDS=(28581,28583,28587);ARMS=('stock_reference','same_fact_dynamic')

def owner(path):
 prior=audit_y600(path);d=json.loads(path.read_text());seed=d['seed'];need(prior['status']=='complete_paired_attempt' and seed in SEEDS,'actual independently audited Y600 complete paired owner')
 w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',d['source'],'patient'));tt=[tree(t) for t in d['trees']];g=choose(q.packet.h()>0,tuple(len(valid(t)) for t in tt),safety(d['initial_chemistry']),active_cap=2);cc0,p0=build(q,m,g,tt,budget_multiple=1.);l0=begin(q,m,d['prepared_scope']['clock'][0],p0.budget,p0.scale);prefix=[r['receipt'] for step in d['prefix_steps'] for r in step['records']];l=append_epoch(q,m,l0,g,p0,prefix);need(eq(asdict(l),d['prefix_ledger']),'actual existing original prefix')
 safe0=safety(d['controlled_chemistry']);w0=d['initial_residual_witness'];det=initial_plan(q,m,l,tt,safe0,w0);cc,p=det['codecs'],det['plan'];c=w0['result']['selected'];mp=dict(facet_zone=c['facet_zone'],facet_offset=c['facet_offset']);s=start(p,l.next_tick-1);out=dict(seed=seed,raw_sha=prior['raw_sha'],arms={})
 for label in ARMS:
  arm=d['arms'][label];ll,pp,st,codes,mapping=l,p,s,cc,mp;rows=[];refs_positive=0
  for row in arm['records']:
   cur=row['current'];safe=tuple(row['safe']);route=tuple(row['route']);bound=suffix(q,m,ll,tt,pp,st,codes,mapping);need(eq(bound,row['pre_suffix']),'same actual current immutable source suffix');refs=structural_choices(q,m,ll,tt,pp,st,codes,mapping,cur,safe,route);need(eq(refs,[z['spec'] for z in row['reference']]),'all structural current choice facts predeclared');obs=[stock_proof(spec,r['stock'],cur,pp,st,codes,d['trees'],safe,route) for spec,r in zip(refs,row['reference'],strict=True)];need(eq(obs,[z['proof'] for z in row['reference']]),'actual same-root current stock proofs replay');ref=select_reference(refs,obs);need((ref['id'] if ref else None)==row['reference_id'],'actual archived current no-reference or stock reference')
   if ref is None:
    candidates,receipt,region=build_rescue(q,m,ll,tt,pp,st,codes,mapping,cur,safe,route,refs,obs);shadow=row['shadow']['raw']['receipt']['frame'];ev=events(shadow,ll.next_tick,4,pp.active_cap);rr=[]
    for spec,np0,ns0,cs0,mp0,sw,built in candidates:
     rr.append(dict(signature_sha=spec['signature_sha'],subset=spec['subset'],current_mass_units=spec['current_mass_units'],full_pending_nominal_units=spec['residual_nominal_units'],forced_lower_ticks=spec['forced_lower_ticks'],stock_shadow_all_requested_own_events=all(ev[z] for z in spec['subset']),physical_authority=False))
    req=receipt['request'];rows.append(dict(tick=ll.next_tick,root_sha=cur['root_sha'],kind=receipt['kind'],actual_stock_reference_choices=len(refs),actual_reference_qualified=False,stock_refusal_statuses=[r['status'] for r in obs],actual_no_drive=bool(row['selected_id'] is None and not any(row['actual']['receipt']['qualified'])),seen_coords=int(validate(q,m,ll)[1].sum()),requested_coordinates=req['requested_coordinates'],request_facts_sha=req['requested_facts_sha'],safe=list(safe),native_route=list(route),stock_shadow_own_events=list(ev),full_pending_nominal_units=receipt['full_pending_nominal_units'],remaining_global_budget=list(bound['remaining_budget']),region_complete=receipt['region_complete'],status=receipt['status'],nominal_candidate_count=len(rr),candidate_signatures=rr,physical_authority=False));need(rows[-1]['actual_no_drive'],'actual reference failed and archived arm committed neutral no-drive')
   else:refs_positive+=1
   # Advance only previously actual committed row, not hypothetical rescue.
   chosen=(pp,st,codes,mapping,bound)
   if ref is not None and label=='same_fact_dynamic':
    ro=next(z for z in obs if z['id']==ref['id']);altern,region,wit=alternatives(q,m,ll,tt,pp,st,codes,mapping,ref,ro,cur,safe,route);need(eq(region,row['region']),'same archived actual lower-dose route alternatives');ao=[];altplan={}
    for (spec,np0,ns0,cs0,mp0,sw,built),z in zip(altern,row['alternatives'],strict=True):
     pr=stock_proof(spec,z['stock'],cur,np0,ns0,cs0,d['trees'],safe,route);need(eq(pr,z['proof']),'same archived actual alternate stock proof');ao.append(pr);altplan[spec['id']]=(np0,ns0,cs0,mp0,sw)
    sel=select_dynamic(ref,ro,region,ao);need(eq(sel,row['selection']),'same actual archived selected geometry');
    if sel['selected_id']!=ref['id']:chosen=altplan[sel['selected_id']]
   np0,ns0,cs0,mp0,sw=chosen;after,ns,receipt=advance(q,m,ll,tt,np0,ns0,cs0,mp0,row['actual']['receipt'],row['actual_scope'],cur['owner_sha'],cur['root_sha'],route,safe,sw);need(eq(asdict(after),row['post_ledger']) and eq(receipt,row['custody']),'actual archived route custody unchanged; no speculative insertion');ll,pp,st,codes,mapping=after,np0,ns,cs0,mp0
  need(eq(asdict(ll),arm['final_ledger']),'actual whole archived route unchanged');out['arms'][label]=dict(actual_groups=len(arm['records']),actual_positive_reference_groups=refs_positive,no_reference_groups=len(rows),no_refs=rows,physical_authority=False)
 return out

def summarize(rows):
 p=[r for a in rows for r in a['no_refs']];types={k:[r for r in p if r['kind']==k] for k in sorted({r['kind'] for r in p})};return dict(actual_groups=sum(a['actual_groups'] for a in rows),actual_positive_reference_groups=sum(a['actual_positive_reference_groups'] for a in rows),no_reference_groups=len(p),strata={k:dict(groups=len(v),nominal_opportunity_groups=sum(r['nominal_candidate_count']>0 for r in v),nominal_signatures=sum(r['nominal_candidate_count'] for r in v),shadow_event_compatible_groups=sum(any(z['stock_shadow_all_requested_own_events'] for z in r['candidate_signatures']) for r in v),shadow_event_compatible_signatures=sum(sum(z['stock_shadow_all_requested_own_events'] for z in r['candidate_signatures']) for r in v)) for k,v in types.items()},nominal_opportunity_groups=sum(r['nominal_candidate_count']>0 for r in p),nominal_signatures=sum(r['nominal_candidate_count'] for r in p),shadow_event_compatible_groups=sum(any(z['stock_shadow_all_requested_own_events'] for z in r['candidate_signatures']) for r in p),shadow_event_compatible_signatures=sum(sum(z['stock_shadow_all_requested_own_events'] for z in r['candidate_signatures']) for r in p),unknown_groups=sum(r['status'].startswith('bounded_') and r['status']!='bounded_exact_rescue_specifications' for r in p),physical_authority=False)

def run(root):
 oo=[owner(root/f'{seed}.json') for seed in SEEDS];prim=summarize([o['arms']['stock_reference'] for o in oo]);sec=summarize([o['arms']['same_fact_dynamic'] for o in oo]);out=dict(previous_independent_owners=3,primary_reference_only=prim,secondary_dynamic_separate_not_added=sec,owners=oo,additional_native_ticks=0,actual_rescue_native_ticks=0,physical_authority=False);return dict(out,sha=digest(out))
if __name__=='__main__':print(json.dumps(run(Path(sys.argv[1])),indent=2))
