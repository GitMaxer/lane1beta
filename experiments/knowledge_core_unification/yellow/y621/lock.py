"""Lock earliest actual archived equal-NOMINAL-dose typed branch permutation.
No physical candidate delivery observed; original actual is zero-dose refusal.
"""
import json,sys,hashlib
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
from experiments.knowledge_core_unification.yellow.y557.plan import build,start
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,validate
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack
from experiments.knowledge_core_unification.yellow.y590.frontier import need,body,stamp
from experiments.knowledge_core_unification.yellow.y600.custody import suffix,advance
from experiments.knowledge_core_unification.yellow.y611.prior import verify_binding
from experiments.knowledge_core_unification.yellow.y619.mapping import solve,Q
SEED,TICK=28671,161

def channels(q,p,mp,codec,target):
 h=q.packet.h();z=1;b=p.batches[z][0];pos={(zz,j+k):(i,k) for i,(zz,j) in enumerate(zip(mp['facet_zone'],mp['facet_offset'],strict=True)) for k in range(4)};raw=unpack(target);out=[]
 for pp,kb,e in zip(b.positions,b.branches,b.electrodes,strict=True):
  i,j=pos[z,pp];u=F(float(raw[e]))*Q;need(i==62 and h[i,j]>0 and u.denominator==1 and codec.electrodes[kb]==e,'exact literal original current pending facet62 physical branch/electrode')
  out.append(dict(fact=[i,j],value=float(h[i,j]),branch=codec.actual_branches[kb],electrode=e,gain=codec.gains[kb],old_units=int(u)))
 need(len(out)==4,'all four original whole facet coordinates');return out

def nominal(q,l,trees,pp,mp,cc,bound,row,cur):
 z=1;raw=row['stock_probe']['raw'];de=raw['receipt']['deliveries'][z];target=raw['receipt']['decision']['targets'][z];need(de['status']=='numeric_refusal' and F(*de['mass'])==0 and de['base']['sha']==raw['branch_rows'][z]['raw_input']['sha'],'actual original observed same-root zero-dose numeric refusal');ch=channels(q,pp,mp,cc[z],target);scope=dict(owner_sha=cur['owner_sha'],root_sha=cur['root_sha'],tick=l.next_tick,zone=z,source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,source_address=list(q.address),old_plan_sha=pp.identity,original_stock_probe_sha=row['stock_probe']['sha'],actual_base_sha=de['base']['sha'],old_target_sha=target['sha'],original_ledger_seal=l.seal,actual_current_route=row['route'],current_safe=row['safe']);full=int(F(*pp.nominal)*Q);remaining=int(F(*bound['remaining_budget'])*Q);result=solve(trees[z],unpack(de['base']),unpack(target),ch,scope,pp.scale,pp.branch_tol,full,remaining,'permute_same_branch_set');need(result['exact_identical_total_feasible'] is True and result['nominal_candidate'] is not None,'exact predeclared equal-nominal typed current map');return result,result['nominal_candidate'],ch

def reconstruct(doc):
 w=world(SEED+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=SEED);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',doc['source'],'patient'));tt=[tree(t) for t in doc['trees']];g=choose(q.packet.h()>0,tuple(len(valid(t)) for t in tt),safety(doc['initial_chemistry']),active_cap=2);cc,p=build(q,m,g,tt,budget_multiple=1.);mp=dict(facet_zone=g.facet_zone,facet_offset=g.facet_offset);l=begin(q,m,doc['shared_scope']['clock'][0],p.budget,p.scale);s=start(p,l.start_tick);need(eq(asdict(l),doc['shared_ledger']),'actual initial source global ledger');prior=[];tonic=0
 for row in doc['arms']['event_marginal']['records']:
  if row['tick']==TICK:return q,m,tt,l,p,s,cc,mp,tonic,row,prior
  cur=row['current'];safe=tuple(row['safe']);route=tuple(row['route']);bound=suffix(q,m,l,tt,p,s,cc,mp);need(eq(bound,row['pre_suffix']),'actual original prior suffix');nom=row['nomination'];sel=row['selected_kind'];chosen=(p,s,cc,mp,bound)
  if sel=='committed_source_bound_candidate':
   b,pp,st,bnd=verify_binding(q,m,l,tt,safe,route,cur,row['panel'],nom);chosen=(pp,st,b['codecs'],b['mapping'],bnd)
  pp,st,codes,mapping,bnd=chosen;actual=row['actual'];after,ns,cust=advance(q,m,l,tt,pp,st,codes,mapping,actual['receipt'],row['actual_scope'],cur['owner_sha'],cur['root_sha'],route,safe,bnd);need(eq(asdict(after),row['post_ledger']) and eq(cust,row['custody']),'actual original prior native selected receipt ledger exact');l,p,s,cc,mp=after,pp,ns,codes,mapping;tonic+=actual['actual_tonic_units'];prior.append(row['tick'])
 raise ValueError('fixed archived current tick not found')

def lock(raw_path,audit_path,archive_path):
 r=raw_path.read_bytes();doc=json.loads(r);aud=json.loads(audit_path.read_text());a=json.loads(archive_path.read_text());body(a);need(doc['seed']==SEED and doc['status']=='complete_paired_attempt' and aud['full_route_pair_exact'] and hashlib.sha256(r).hexdigest()==aud['raw_sha']==a['prior_raw_sha'],'previous actual independently audited full source route');e=min((o for o in a['observations'] if o['permuted']['exact_identical_total_feasible']),key=lambda z:z['tick']);need(e['tick']==TICK and a['permuted_same_branch_set_identical_total_feasible']==4 and a['additional_native_ticks']==0,'fixed earliest equal nominal archive-chosen exploratory root');q,m,tt,l,p,s,cc,mp,tonic,row,prior=reconstruct(doc);need(prior==[157,158,159,160] and tonic==405 and row['reason']=='stock_branch_inverse_refusal' and row['selected_kind']=='committed_stock_no_drive' and row['nomination']['selected']['zone']==1,'exact original actual prior driven three facets and one zero-drive tick');cur=row['current'];b,pp,st,bnd=verify_binding(q,m,l,tt,tuple(row['safe']),tuple(row['route']),cur,row['panel'],row['nomination']);result,candidate,ch=nominal(q,l,tt,pp,b['mapping'],b['codecs'],bnd,row,cur);need(candidate['sha']==e['permuted']['nominal_candidate']['typed_current_map_sha'] and candidate['old_current_units']==candidate['new_current_units']==940849,'exact predeclared earliest equal nominal typed map no other candidate');v,seen=validate(q,m,l);need(int(seen.sum())==12 and q.packet.h()[62].min()>0,'exact original old12 and pending4 whole facet62')
 return stamp(dict(seed=SEED,tick=TICK,raw_archive_sha=aud['raw_sha'],mapping_archive_sha=a['sha'],archive_current_root_sha=cur['root_sha'],archive_current_owner_sha=cur['owner_sha'],archive_current_rng=cur['rng'],archive_current_clock=cur['clock'],archive_current_resource_sha=cur['resource']['sha'],archive_shared_scope=doc['shared_scope'],archive_prepared_scope=doc['prepared_scope'],archive_history_sha=doc['history_sha'],archive_shared_model_sha=doc['shared_model_sha'],archive_current_model_sha=row['nomination']['model_before_sha'],prior_actual_ticks=prior,prior_tonic_units=tonic,source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,source=doc['source'],tree_pins=doc['tree_pins'],frozen_weight=doc['weight'],old_ledger_seal=l.seal,old_measured_sha=l.measured['sha'],old_seen_sha=l.seen['sha'],old_seen_count=int(seen.sum()),global_budget=l.budget,old_spent=l.spent,remaining_global_Q22_units=candidate['remaining_global_units'],actual_current_route=row['route'],current_safe=row['safe'],old_nominal_plan_sha=pp.identity,old_nominal_action_sha=row['stock_probe']['scope']['action_sha'],old_nominal_current_Q22_units=candidate['old_current_units'],old_nominal_target_sha=candidate['old_target_sha'],old_actual_stock_probe_sha=row['stock_probe']['sha'],old_actual_base_sha=candidate['actual_base_sha'],old_committed_no_drive_sha=digest(row['actual']),candidate_typed_map_sha=candidate['sha'],candidate_target_sha=candidate['new_target']['sha'],candidate_current_Q22_units=candidate['new_current_units'],candidate_entries=[{k:v for k,v in x.items() if k!='new_gain_exact'} for x in candidate['entries']],requested_facts_sha=row['panel']['requested_facts_sha'],requested_coordinates=4,actual_original_delivery='numeric_refusal_zero_dose',radius16_unchanged=True,physical_authority=False))
if __name__=='__main__':print(json.dumps(lock(*map(Path,sys.argv[1:])),indent=2))
