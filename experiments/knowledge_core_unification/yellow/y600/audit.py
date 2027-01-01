"""Independent original prefix, full-route current native receipt, stock
candidate geometry selection and immutable per-current factual ledger replay.
Raw native evidence stays local; summary only is portable."""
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
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,choices,propose
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,validate
from experiments.knowledge_core_unification.yellow.y563.audit import audit_segment
from experiments.knowledge_core_unification.yellow.y564.frontier import solve_current as initial_region,detached_plan as initial_plan
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpair
from experiments.knowledge_core_unification.yellow.y590.frontier import need
from experiments.knowledge_core_unification.yellow.y593.audit import replay
from .custody import suffix,advance
from .policy import reference_spec,alternatives,select_reference,select_dynamic
from .observe import stock_proof
from .run import SEEDS,ARMS,PHASES,pair_result

def audit(raw_path):
 bytes_=raw_path.read_bytes();doc=json.loads(bytes_);seed=doc['seed'];need(seed in SEEDS,'predeclared fresh fixed cohort owner');out=dict(seed=seed,status=doc['status'],raw_sha=hashlib.sha256(bytes_).hexdigest(),physical_ticks=doc['physical_ticks'],preview_ticks=doc['preview_ticks'],training_ticks=doc['training_ticks'],warmup_ticks=doc['warmup_ticks'],prefix_counts=doc['prefix_counts'],arms={},physical_authority=False,energy_authority=False)
 if doc['status']=='engineering_failure':out.update(engineering_partial_unverified=True,error=doc.get('error'));return out
 assert doc['training_ticks']==20 and doc['warmup_ticks']==8 and len(doc['warmup'])==8 and doc['prepared_rest_rollback_exact'];rest=doc['prepared_scope'];assert rest['clock']==[28,28] and rest['weight']==doc['weight'];w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);name=sorted(w.states)[1];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));tt=[tree(t) for t in doc['trees']];caps=tuple(len(valid(t)) for t in tt);assert caps==tuple(doc['capacities']) and [BranchCodec.pin(t) for t in tt]==doc['tree_pins'] and q.packet.source_pin==doc['source_pin'] and q.packet.h_sha==doc['h_sha'] and name==doc['source']
 g=choose(q.packet.h()>0,caps,safety(doc['initial_chemistry']),active_cap=2);cc0,p0=build(q,m,g,tt,budget_multiple=1.);assert eq(asdict(g),doc['geometry']) and eq(asdict(p0),doc['plan']) and p0.budget==p0.nominal;l0=begin(q,m,28,p0.budget,p0.scale);s0=start(p0,28);prefix=[];l=l0;pc=dict(committed=0,preview=0);pinv=0
 for step in doc['prefix_steps']:
  s0,a=audit_segment(doc,cc0,p0,'correct',step,s0);pc['committed']+=a['committed'];pc['preview']+=a['speculative'];pinv+=a['inverse_checks'];prefix.extend(r['receipt'] for r in step['records'])
  if prefix:l=append_epoch(q,m,l0,g,p0,prefix)
 assert pc==doc['prefix_counts'] and eq(asdict(l),doc['prefix_ledger']);vv,seen=validate(q,m,l);pending=(q.packet.h()>0)&~seen;assert int(seen.sum())==doc['prefix_observed'] and len(prefix)<=4 and (not len(prefix)>1 or not validate(q,m,append_epoch(q,m,l0,g,p0,prefix[:-1]))[1].any());out.update(prefix_observed=int(seen.sum()),prefix_inverse_checks=pinv,shared_prefix_actual=True)
 if not prefix or not seen.any() or not pending.any() or s0.status!='running':assert doc['status']=='shared_prefix_admission_refusal' and not doc['arms'];assert doc['physical_ticks']==28+pc['committed'] and doc['preview_ticks']==pc['preview'];return out
 block=min(g.facet_zone[i] for i in np.flatnonzero(pending.any(axis=1)));ch=doc['controlled_chemistry'];safe0=safety(ch);assert doc['blocked_zone']==block and safe0==tuple(i!=block for i in range(4)) and ch['atp'][block]==.20 and ch['ado'][block]==.80;old=doc['prefix_scope']['resource'];assert old['tick']==ch['tick'] and old['phase']==ch['phase'] and old['global_ado']==ch['global_ado'] and all(ch[k][z]==old[k][z] for k in ('atp','ado') for z in range(4) if z!=block)
 witness=initial_region(q,m,l,tt,safe0);assert eq(witness,doc['initial_residual_witness']);
 if witness['result']['status'] not in ('baseline_feasible','alternate_detached_feasible'):assert doc['status']=='shared_residual_admission_refusal' and not doc['arms'];assert doc['physical_ticks']==28+pc['committed'] and doc['preview_ticks']==pc['preview'];return out
 det=initial_plan(q,m,l,tt,safe0,witness);cc,p=det['codecs'],det['plan'];c=witness['result']['selected'];mp=dict(facet_zone=c['facet_zone'],facet_offset=c['facet_offset']);s=start(p,l.next_tick-1);assert eq(asdict(p),doc['shared_plan']) and eq(mp,doc['shared_mapping']) and eq(suffix(q,m,l,tt,p,s,cc,mp),doc['shared_suffix']);cur0=doc['shared_scope'];assert cur0['clock']==[l.next_tick-1]*2 and cur0['h_sha']==q.packet.h_sha and cur0['source_pin']==q.packet.source_pin and cur0['weight']==doc['weight'] and doc['status']=='complete_paired_attempt' and set(doc['arms'])==set(ARMS)
 tc=28+pc['committed'];ts=pc['preview']
 for label in ARMS:
  arm=doc['arms'][label];assert eq(arm['start_scope'],cur0) and eq(arm['start_ledger'],asdict(l)) and eq(arm['start_plan'],asdict(p)) and eq(arm['start_mapping'],mp) and arm['shared_owner_rollback_exact'];ll,pp,st,codes,mapping=l,p,s,cc,mp;counts={k:0 for k in PHASES};inv=loc=remaps=savings=0;last=cur0['resource'];start_raw=[]
  for row in arm['records']:
   assert row['tick']==ll.next_tick and row['status']=='actual_committed_raw_parity_exact' and ll.next_tick<=ll.start_tick+ll.max_ticks;bound=suffix(q,m,ll,tt,pp,st,codes,mapping);assert eq(bound,row['pre_suffix']) and row['pre_ledger_seal']==ll.seal and row['plan_sha']==pp.identity
   cur=row['current'];safe=tuple(row['safe']);route=tuple(row['route']);assert eq(cur['resource'],last) and cur['clock']==[ll.next_tick-1]*2 and cur['source_pin']==q.packet.source_pin and cur['h_sha']==q.packet.h_sha and cur['weight']==doc['weight'] and safety(cur['resource'])==safe
   if not start_raw:assert eq(cur,cur0)
   sh=row['shadow'];assert sh['sha']==digest(sh['raw']) and sh['restored']==dict(root_sha=cur['root_sha'],rng=cur['rng'],clock=cur['clock'],resource_sha=cur['resource']['sha'],same_life=True) and sh['scope']['root_sha']==cur['root_sha'] and sh['scope']['owner_sha']==cur['owner_sha'] and tuple(sh['raw']['receipt']['frame']['active'])==route and not any(sh['raw']['receipt']['qualified']) and sh['raw']['actual_tonic_units']==0;_,i,j=replay(sh['raw'],pp,st,codes,doc['trees'],sh['scope'],cur['resource']);inv+=i;counts['shadow']+=1
   opts=[reference_spec(q,m,ll,tt,pp,st,codes,mapping,z['subset'],cur,safe,route) for z in choices(pp,st,safe) if set(z['subset'])<=set(route)];refobs=[];all_receipts={};assert len(opts)==len(row['reference'])
   for spec,a in zip(opts,row['reference'],strict=True):
    assert eq(spec,a['spec']);pr=stock_proof(spec,a['stock'],cur,pp,st,codes,doc['trees'],safe,route);assert eq(pr,a['proof']);refobs.append(pr);all_receipts[spec['id']]=a['stock'];inv+=pr['actual_branch_inverse_zones'];loc+=len(pr['stock_observed_zones']);counts['reference_stock']+=1
   ref=select_reference(opts,refobs);assert (ref['id'] if ref else None)==row['reference_id'];selected=ref;chosen=(pp,st,codes,mapping,bound);selected_receipt=all_receipts[ref['id']] if ref else sh
   if ref is not None and label=='same_fact_dynamic':
    ro=next(z for z in refobs if z['id']==ref['id']);altern,region,wit=alternatives(q,m,ll,tt,pp,st,codes,mapping,ref,ro,cur,safe,route);assert eq(region,row['region']) and wit['result']['sha']==row['region_result_sha'] and len(altern)==len(row['alternatives']);ao=[];altplan={}
    for (spec,np0,ns0,cs0,mp0,sw,built),a in zip(altern,row['alternatives'],strict=True):
     assert eq(spec,a['spec']) and eq(asdict(np0),a['plan']) and eq(mp0,a['mapping']) and eq(sw,a['suffix']);pr=stock_proof(spec,a['stock'],cur,np0,ns0,cs0,doc['trees'],safe,route);assert eq(pr,a['proof']);ao.append(pr);altplan[spec['id']]=(spec,np0,ns0,cs0,mp0,sw);all_receipts[spec['id']]=a['stock'];inv+=pr['actual_branch_inverse_zones'];loc+=len(pr['stock_observed_zones']);counts['alternative_stock']+=1
    sel=select_dynamic(ref,ro,region,ao);assert eq(sel,row['selection'])
    if sel['selected_id']!=ref['id']:
     selected,np0,ns0,cs0,mp0,sw=altplan[sel['selected_id']];chosen=(np0,ns0,cs0,mp0,sw);selected_receipt=all_receipts[selected['id']]
   else:assert not row['alternatives'] and 'region' not in row and 'selection' not in row
   np0,ns0,cs0,mp0,sw=chosen;sub=tuple(selected['subset']) if selected else ();assert row['selected_id']==(selected['id'] if selected else None) and row['selected_plan_sha']==np0.identity and row['selected_preview_sha']==selected_receipt['sha'];actual=row['actual'];assert digest(actual)==selected_receipt['sha'] and actual['actual_tonic_units']==0;ns_replay,i,j=replay(actual,np0,ns0,cs0,doc['trees'],actual['resource']['scope'],cur['resource'],probe=bool(selected));inv+=i;counts['committed']+=1;last=actual['resource']['post'];start_raw.append(digest(actual))
   after,ns,cust=advance(q,m,ll,tt,np0,ns0,cs0,mp0,actual['receipt'],row['actual_scope'],cur['owner_sha'],cur['root_sha'],route,safe,sw);assert ns==ns_replay and eq(cust,row['custody']) and eq(asdict(after),row['post_ledger']) and eq(asdict(ns),row['post_state'])
   if selected:assert cust['full_requested'] and cust['actual_added_sha']==selected['requested_facts_sha'] and F(*cust['actual_spent'])*2**22==selected['current_mass_units']
   else:assert cust['actual_added_count']==0 and F(*cust['actual_spent'])==0
   change=bool(ref and selected and selected['id']!=ref['id']);assert row['remapped']==change
   if change:remaps+=1;savings+=row['selection']['current_nominal_saving_units']
   ll,pp,st,codes,mapping=after,np0,ns,cs0,mp0
  finalv,finals=validate(q,m,ll);complete=bool(np.array_equal(finals,q.packet.h()>0));assert eq(asdict(ll),arm['final_ledger']) and int(finals.sum())==arm['observed'] and int((q.packet.h()>0).sum())==arm['required'] and float(np.max(abs(finalv-q.packet.h())))==arm['max_error'] and finalv[seen].tobytes()==vv[seen].tobytes() and np.all(finals[seen]) and arm['old_prefix_bitwise'] and arm['whole_route_actual_stock_only'];assert complete==(arm['status']=='qualified_complete_field') and eq(arm['final_scope']['resource'],last) and arm['final_scope']['clock']==[ll.next_tick-1]*2 and counts==arm['counts'] and remaps==arm['remaps'] and savings==arm['same_current_saving_units'];tc+=counts['committed'];ts+=sum(counts[k] for k in PHASES[:-1]);out['arms'][label]=dict(status=arm['status'],counts=counts,actual_selected_raw_parity=counts['committed'],actual_measured_inverse_checks=inv,actual_stock_comparator_observations=loc,actual_old_prefix_bitwise=True,actual_shared_owner_rollback=True,observed=arm['observed'],required=arm['required'],max_error=arm['max_error'],global_actual_spent=ll.spent,remaps=remaps,same_current_saving_units=savings,wall_seconds=arm['wall_seconds'],physical_authority=False)
 assert tc==doc['physical_ticks'] and ts==doc['preview_ticks'];comp=pair_result(doc['arms']['stock_reference'],doc['arms']['same_fact_dynamic']);assert eq(comp,doc['comparison']);out['comparison']=comp;out['full_route_pair_exact']=True;return out

def summarize(directory):
 records=[audit(directory/f'{seed}.json') for seed in SEEDS];comp=[x['comparison'] for x in records if 'comparison' in x];benefit=[c for c in comp if c.get('strict_branch_dose_benefit_no_elapsed_penalty')];loss=[c for c in comp if c['reference_complete'] and not c['dynamic_complete']];out=dict(fixed_owners=list(SEEDS),attempts=records,actual_attempted_owners=len(records),actual_full_route_pairs=len(comp),reference_complete=sum(c['reference_complete'] for c in comp),dynamic_complete=sum(c['dynamic_complete'] for c in comp),no_elapsed_penalty_strict_branch_benefit=len(benefit),completion_regressions=len(loss),physical_ticks=sum(r['physical_ticks'] for r in records),preview_ticks=sum(r['preview_ticks'] for r in records),qualified_small_cohort=bool(len(comp)==3 and len(benefit)>=2 and not loss),physical_authority=False,energy_authority=False,production_activation=False);return dict(out,sha=digest(out))
if __name__=='__main__':
 p=Path(sys.argv[1]);print(json.dumps(summarize(p) if p.is_dir() else audit(p),indent=2))
