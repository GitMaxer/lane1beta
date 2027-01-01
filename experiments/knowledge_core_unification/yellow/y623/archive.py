"""Read-only actual Y611 and Y621 archive inventory/nominal replay. Raw
arrays remain local. The generalized typed plan is a NEW detached action;
never relabel Y621 actual receipt as Y623 actual native execution."""
import json,sys,hashlib
from pathlib import Path
from dataclasses import asdict
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,validate
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y590.frontier import need,body,stamp
from experiments.knowledge_core_unification.yellow.y600.custody import suffix,advance
from experiments.knowledge_core_unification.yellow.y611.prior import verify_binding
from .authority import prepare

def archive_path(path):
 bytes_=path.read_bytes();doc=json.loads(bytes_);aud=json.loads(path.with_suffix('.audit.json').read_text());seed=doc['seed'];need(aud['full_route_pair_exact'] and hashlib.sha256(bytes_).hexdigest()==aud['raw_sha'] and doc['status']=='complete_paired_attempt','actual independently audited original complete pair');w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',doc['source'],'patient'));tt=[tree(t) for t in doc['trees']];caps=tuple(len(valid(t)) for t in tt);assert [BranchCodec.pin(t) for t in tt]==doc['tree_pins'];g=choose(q.packet.h()>0,caps,safety(doc['initial_chemistry']),active_cap=2);cc0,p0=build(q,m,g,tt,budget_multiple=1.);mp0=dict(facet_zone=g.facet_zone,facet_offset=g.facet_offset);l0=begin(q,m,doc['shared_scope']['clock'][0],p0.budget,p0.scale);s0=start(p0,l0.start_tick);assert eq(asdict(l0),doc['shared_ledger']);out=[];counts=dict(actual_route_ticks=0,actual_original_stock_probes=0,actual_numeric_refusals=0,actual_original_positive_qualifications=0,actual_typed_nominal_feasible=0,actual_typed_nominal_equal=0,actual_typed_nominal_nonincrease=0,actual_typed_unknown=0)
 for mode in ('gibbs_route','event_marginal'):
  l,p,s,cc,mp=l0,p0,s0,cc0,mp0;arm=doc['arms'][mode]
  for row in arm['records']:
   counts['actual_route_ticks']+=1;cur=row['current'];safe=tuple(row['safe']);route=tuple(row['route']);bound=suffix(q,m,l,tt,p,s,cc,mp);assert eq(bound,row['pre_suffix']);chosen=(p,s,cc,mp,bound);z=row['nomination']['selected']['zone'] if row['nomination']['selected'] else None
   if 'stock_probe' in row:
    counts['actual_original_stock_probes']+=1;b,pp,st,bnd=verify_binding(q,m,l,tt,safe,route,cur,row['panel'],row['nomination']);codes,mapping=b['codecs'],b['mapping'];stock=row['stock_probe'];de=stock['raw']['receipt']['deliveries'][z]
    if de is not None and de['status']=='numeric_refusal' and F(*de['mass'])==0:
     counts['actual_numeric_refusals']+=1;assert row['reason']=='stock_branch_inverse_refusal' and row['selected_kind']=='committed_stock_no_drive';b1,ob=prepare(q,m,l,tt,pp,st,codes,mapping,cur,safe,route,stock,doc['trees']);record=dict(seed=seed,mode=mode,tick=row['tick'],zone=z,requested_coordinates=ob['requested_coordinates'],original_facts_sha=ob['requested_facts_sha'],original_stock_sha=stock['sha'],actual_numeric_base_sha=de['base']['sha'],old_current_Q22=ob['old_current_units'],old_full_pending_Q22=ob['old_pending_units'],remaining_global_Q22=ob['remaining_global_units'],status=ob['status'],old_actual_branch_Q22=0,old_actual_tonic_Q8=0,search_sha=ob['search']['sha'],physical_authority=False)
     if b1:
      counts['actual_typed_nominal_feasible']+=1;t=b1['typed'];counts['actual_typed_nominal_equal']+=int(t['new_current_units']==t['old_current_units']);counts['actual_typed_nominal_nonincrease']+=int(t['new_current_units']<=t['old_current_units']);record.update(typed_map_sha=t['sha'],typed_target_sha=t['new_target']['sha'],typed_current_Q22=t['new_current_units'],typed_full_pending_Q22=t['new_full_pending_units'],typed_mode=t['mode'],typed_only_plan_sha=b1['plan'].identity,standard_future_plan_unmodified=True)
     else:counts['actual_typed_unknown']+=int(ob['status']=='bounded_unknown_refusal')
     out.append(record)
    if row['selected_kind']=='committed_source_bound_candidate':counts['actual_original_positive_qualifications']+=1;chosen=(pp,st,codes,mapping,bnd)
   pp,st,codes,mapping,bnd=chosen;after,ns,cust=advance(q,m,l,tt,pp,st,codes,mapping,row['actual']['receipt'],row['actual_scope'],cur['owner_sha'],cur['root_sha'],route,safe,bnd);assert eq(asdict(after),row['post_ledger']) and eq(cust,row['custody']);l,p,s,cc,mp=after,pp,ns,codes,mapping
  assert eq(asdict(l),arm['final_ledger'])
 return dict(seed=seed,raw_sha=aud['raw_sha'],counts=counts,numeric_refusals=out,physical_authority=False)

def archive(y611,y621):
 rows=[archive_path(y611/f'{s}.json') for s in (28671,28673,28677)];counts={k:sum(r['counts'][k] for r in rows) for k in rows[0]['counts']};a=y621/'28671.json';raw=a.read_bytes();p=json.loads(raw);aud=json.loads(a.with_suffix('.audit.json').read_text());need(aud['fixed_current_pair_exact'] and hashlib.sha256(raw).hexdigest()==aud['raw_sha'] and aud['alternate']['actual_commit'] and aud['actual_prior_selected_raw_parity']==5,'prior actual independently audited Y621 fixed current');old=next(v for r in rows for v in r['numeric_refusals'] if v['seed']==28671 and v['tick']==161);need(p['alternate']['typed']['new_target']['sha']==old['typed_target_sha'] and p['alternate']['typed']['new_current_units']==old['typed_current_Q22']==old['old_current_Q22'] and p['alternate']['custody']['actual_new_count']==old['requested_coordinates'] and p['alternate']['custody']['actual_old_prefix_bitwise'],'generalized mathematical target same separately actual earlier fixed typed panel; no reauthorizing different action');receipt=dict(raw_sha=aud['raw_sha'],same_explicit_target=True,same_nominal_Q22=old['typed_current_Q22'],earlier_actual_new_coordinates=aud['alternate']['actual_new_coordinates'],earlier_actual_old_bytes_exact=aud['alternate']['actual_old_prefix_bitwise'],earlier_actual_branch=aud['alternate']['actual_current_branch'],earlier_actual_tonic_units=aud['alternate']['actual_current_tonic_units'],earlier_actual_field_error=aud['alternate']['max_error'],generalized_action_identity_distinct=True,generalized_native_execution=False,physical_authority=False);return stamp(dict(owners=rows,total=counts,prior_earlier_fixed_typed_panel=receipt,additional_native_ticks=0,additional_speculative_native_ticks=0,physical_authority=False,production_activation=False))
if __name__=='__main__':print(json.dumps(archive(*map(Path,sys.argv[1:])),indent=2))
