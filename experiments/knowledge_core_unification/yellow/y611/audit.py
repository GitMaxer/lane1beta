"""Independent calibration/history, prior-before-shadow nomination and
actual one-commit per tick native whole-fact route audit. Shadow labels only
update after separately committed actual current tick, no future information.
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
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,events
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,validate
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y584.resources import verify_transition
from experiments.knowledge_core_unification.yellow.y591.phys import pools
from experiments.knowledge_core_unification.yellow.y593.audit import replay
from experiments.knowledge_core_unification.yellow.y590.frontier import need
from experiments.knowledge_core_unification.yellow.y600.custody import suffix,advance
from experiments.knowledge_core_unification.yellow.y604.archive import calibrate
from experiments.knowledge_core_unification.yellow.y605.score import EVENT_LOCK
from experiments.knowledge_core_unification.yellow.y598.score import LOCK
from .prior import ModelTape,proposal_panel,verify_binding
from .qualification import stock_stage,qualify,TICK_CAP,TOTAL_CAP
from .run import SEEDS,HISTORY,ARMS,PHASES,compare

def audit(raw_path,cal_path,route_lock_path,event_lock_path,calibrated=None):
 bytes_=raw_path.read_bytes();doc=json.loads(bytes_);seed=doc['seed'];need(seed in SEEDS,'predeclared fresh fixed owner');out=dict(seed=seed,status=doc['status'],raw_sha=hashlib.sha256(bytes_).hexdigest(),physical_ticks=doc['physical_ticks'],preview_ticks=doc['preview_ticks'],training_ticks=doc['training_ticks'],warmup_ticks=doc['warmup_ticks'],history_ticks=doc['history_ticks'],arms={},physical_authority=False,energy_authority=False)
 if doc['status']=='engineering_failure':out.update(engineering_partial_unverified=True,error=doc.get('error'));return out
 rl=json.loads(route_lock_path.read_text());el=json.loads(event_lock_path.read_text());seal,rw,rb,ew,eb=calibrated or calibrate(cal_path,rl);assert digest(seal)==digest(el) and seal['seal']==EVENT_LOCK==doc['event_cal_seal'] and rl['seal']==LOCK==doc['cal_seal'];assert doc['training_ticks']==20 and doc['warmup_ticks']==8 and len(doc['warmup'])==8
 w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);name=sorted(w.states)[1];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));tt=[tree(t) for t in doc['trees']];caps=tuple(len(valid(t)) for t in tt);assert caps==tuple(doc['capacities']) and [BranchCodec.pin(t) for t in tt]==doc['tree_pins'] and q.packet.source_pin==doc['source_pin'] and q.packet.h_sha==doc['h_sha'] and name==doc['source'];g=choose(q.packet.h()>0,caps,safety(doc['initial_chemistry']),active_cap=2);cc0,p0=build(q,m,g,tt,budget_multiple=1.);mp0=dict(facet_zone=g.facet_zone,facet_offset=g.facet_offset);assert eq(asdict(g),doc['geometry']) and eq(asdict(p0),doc['plan']) and eq(mp0,doc['mapping']) and p0.budget==p0.nominal
 tape=ModelTape(rw,rb,ew,doc['initial_clock'][0]);assert tape.pin()==doc['initial_model_sha'];hr=raw_path.with_name(f'{seed}.history.jsonl').read_bytes();assert hashlib.sha256(hr).hexdigest()==doc['history_sha'];rows=[json.loads(line) for line in hr.splitlines()];assert len(rows)==doc['history_ticks']<=HISTORY;prev=doc['initial_resource'];cfg=doc['phys_cfg']
 for r in rows:
  pre,post=r['pre'],r['post'];hpre=tape.prepare_history(pre);assert eq(hpre,r['history_pre']) and eq(pre,prev) and all(safety(pre)) and verify_transition(r['resource'],pre,dict(tick=post['tick'],scope='actual_source_free_history'),r['frame']) and eq(r['resource']['post'],post) and pools(pre,post,r['dt'],cfg)==r['pool_error'];update=tape.commit_history(hpre,r['frame']);assert eq(update,r['model_update']);prev=post
 assert tape.pin()==doc['history_model_sha'];rest=doc['prepared_scope'];assert eq(rest['resource'],prev) and rest['clock']==[tape.last_tick]*2 and rest['weight']==doc['weight'];out.update(actual_source_free_history_model_updates=len(rows),history_sha=doc['history_sha'],shared_prior_model_sha=tape.pin())
 if doc['status']=='natural_history_admission_refusal':assert not doc['arms'] and doc['physical_ticks']==28+len(rows) and doc['preview_ticks']==0;return out
 assert doc['status']=='complete_paired_attempt' and doc['prepared_rest_rollback_exact'] and set(doc['arms'])==set(ARMS) and len(rows)==HISTORY;cur0=doc['shared_scope'];assert eq(cur0['resource'],rest['resource']) and cur0['clock']==rest['clock'] and doc['shared_model_sha']==tape.pin();l0=begin(q,m,cur0['clock'][0],p0.budget,p0.scale);s0=start(p0,l0.start_tick);assert eq(asdict(l0),doc['shared_ledger']);tc=28+len(rows);ts=0
 for mode in ARMS:
  arm=doc['arms'][mode];model=tape.clone();assert eq(arm['start_scope'],cur0) and eq(arm['start_ledger'],asdict(l0)) and eq(arm['start_plan'],asdict(p0)) and eq(arm['start_mapping'],mp0) and arm['start_model_sha']==model.pin() and arm['shared_owner_rollback_exact'];l,p,s,cc,mp=l0,p0,s0,cc0,mp0;counts={k:0 for k in PHASES};inv=loc=source=nomcount=covered=hit=tonic=updates=counterfactual=labeldiff=0;refusals={};last=cur0['resource'];first_row=True
  for row in arm['records']:
   assert row['tick']==l.next_tick and row['status']=='actual_committed_then_stock_shadow_update' and l.next_tick<=l.start_tick+l.max_ticks;bound=suffix(q,m,l,tt,p,s,cc,mp);assert eq(bound,row['pre_suffix']) and row['pre_ledger_seal']==l.seal and row['plan_sha']==p.identity and row['spent_tonic_before']==tonic
   cur=row['current'];safe=tuple(row['safe']);assert eq(cur['resource'],last) and cur['clock']==[l.next_tick-1]*2 and cur['source_pin']==q.packet.source_pin and cur['h_sha']==q.packet.h_sha and cur['weight']==doc['weight'] and safety(cur['resource'])==safe and model.last_tick==l.next_tick-1
   if first_row:assert eq(cur,cur0);first_row=False
   # Reconstruct the nomination using only actual pre-state and pending
   # literal source geometry. Read the actual shadow only after this check.
   panel=proposal_panel(q,m,l,tt,safe);assert eq(panel,row['panel']);nom=model.nominate(cur['resource'],panel,cur,mode);assert eq(nom,row['nomination']);proposal=nom['selected'];sh=row['shadow'];route=tuple(row['route']);ev=events(sh['raw']['receipt']['frame'],l.next_tick,4,2);assert sh['sha']==digest(sh['raw']) and sh['restored']==dict(root_sha=cur['root_sha'],rng=cur['rng'],clock=cur['clock'],resource_sha=cur['resource']['sha'],same_life=True) and sh['scope']['root_sha']==cur['root_sha'] and sh['scope']['owner_sha']==cur['owner_sha'] and tuple(sh['raw']['receipt']['frame']['active'])==route and list(ev)==row['stock_shadow_event'] and not any(sh['raw']['receipt']['qualified']) and sh['raw']['actual_tonic_units']==0;_,i,j=replay(sh['raw'],p,s,cc,doc['trees'],sh['scope'],cur['resource']);inv+=i;counts['shadow']+=1
   selected=sh;chosen=(p,s,cc,mp,bound);pr=None;kind='committed_stock_no_drive';reason=panel['status'] if proposal is None and panel['status']!='complete_nominal_proposal_panel' else 'no_exact_nominal_proposal' if proposal is None else 'route_unavailable'
   if proposal is not None:
    nomcount+=1;z=proposal['zone'];covered+=int(z in route);hit+=int(ev[z]);assert row['nominated_zone']==z and row['route_covered']==(z in route) and row['shadow_event_hit']==bool(ev[z])
    if z in route:
     try:built,pp,st,bnd=verify_binding(q,m,l,tt,safe,route,cur,panel,nom)
     except ValueError as ex:
      assert str(ex) in ('actual route complete exact region required','identical before-route structural candidate under actual route, no substitution') and row['binding_refusal']==str(ex) and 'stock_probe' not in row;reason='actual_route_exact_binding_refusal'
     else:
      codes,mapping=built['codecs'],built['mapping'];assert eq(asdict(pp),row['bound_plan']) and eq(mapping,row['bound_mapping']) and eq(bnd,row['bound_suffix']) and built['sha']==row['built_sha'];stock=row['stock_probe'];stage=stock_stage(nom,stock,cur,pp,st,codes,doc['trees'],safe,route,tonic);assert eq(stage,row['conditional_stage']);counts['stock_probe']+=1;loc+=sum(x is not None for x in stage['prepared']['observations']);active=row.get('active_preview');candidate,proof=qualify(nom,stock,stage,active,cur,pp,st,codes,doc['trees'],safe,route,tonic);assert eq(proof,row['candidate_proof']);inv+=proof['actual_branch_inverse_checks'];loc+=proof['actual_local_checks'];counts['active_preview']+=int(active is not None);reason=stage['status'] if not stage['admitted_to_exact_preview'] else proof['status']
      if proof['qualified']:selected=candidate;chosen=(pp,st,codes,mapping,bnd);pr=stage['prepared'] if proof['execution_kind']=='joint' else None;kind='committed_source_bound_candidate';reason='qualified_actual_nominated_candidate'
    else:assert 'stock_probe' not in row and 'active_preview' not in row
   else:assert 'stock_probe' not in row and 'active_preview' not in row and 'nominated_zone' not in row
   pp,st,codes,mapping,bnd=chosen;sub=(proposal['zone'],) if kind=='committed_source_bound_candidate' else ();assert row['selected_kind']==kind and row['selected_preview_sha']==selected['sha'] and row['reason']==reason;actual=row['actual'];assert digest(actual)==selected['sha'];ns,i,j=replay(actual,pp,st,codes,doc['trees'],actual['resource']['scope'],cur['resource'],prepared=pr,probe=bool(sub and pr is None));inv+=i;loc+=j;counts['committed']+=1;last=actual['resource']['post'];u=actual['actual_tonic_units'];assert type(u) is int and 0<=u<=TICK_CAP and tonic+u<=TOTAL_CAP and (u==0 if not sub else True);tonic+=u;assert tonic==row['actual_tonic_spent'];after,ns2,cust=advance(q,m,l,tt,pp,st,codes,mapping,actual['receipt'],row['actual_scope'],cur['owner_sha'],cur['root_sha'],route,safe,bnd);assert ns==ns2 and eq(asdict(after),row['post_ledger']) and eq(cust,row['custody'])
   if sub:assert cust['full_requested'] and cust['actual_added_count']==panel['requested_coordinates'] and cust['actual_added_sha']==panel['requested_facts_sha'] and F(*cust['actual_spent'])*2**22==proposal['current_mass_units'];source+=1
   else:assert cust['actual_added_count']==0 and F(*cust['actual_spent'])==0;refusals[reason]=refusals.get(reason,0)+1
   upd=model.advance_after_commit(nom,sh,actual,selected['sha'],kind);assert eq(upd,row['model_update']) and not upd['treated_events_used_for_training'];updates+=1;counterfactual+=int(bool(sub));labeldiff+=int(upd['stock_event']!=upd['committed_treated_event']);l,p,s,cc,mp=after,pp,ns,codes,mapping
  finalv,finals=validate(q,m,l);complete=np.array_equal(finals,q.packet.h()>0);assert eq(asdict(l),arm['final_ledger']) and int(finals.sum())==arm['observed'] and int((q.packet.h()>0).sum())==arm['required'] and float(np.max(abs(finalv-q.packet.h())))==arm['max_error'] and complete==(arm['status']=='qualified_complete_field') and eq(arm['final_scope']['resource'],last) and arm['final_scope']['clock']==[l.next_tick-1]*2 and model.pin()==arm['final_model_sha'] and model.pending is None and model.last_tick==l.next_tick-1 and counts==arm['counts'] and tonic==arm['actual_tonic_spent'] and source==arm['source_commits'] and nomcount==arm['nomination_count'] and covered==arm['route_covered'] and hit==arm['shadow_event_hits'] and updates==arm['stock_shadow_updates']==counts['committed'] and counterfactual==arm['counterfactual_shadow_updates']==source and eq(refusals,arm['refusals']);tc+=counts['committed'];ts+=sum(counts[k] for k in PHASES[:-1]);out['arms'][mode]=dict(status=arm['status'],counts=counts,actual_selected_raw_parity=counts['committed'],actual_measured_inverse_checks=inv,actual_local_checks=loc,actual_source_commits=source,actual_stock_shadow_updates=updates,actual_counterfactual_stock_shadow_updates=counterfactual,stock_vs_treated_event_mask_differences=labeldiff,nomination_count=nomcount,route_covered=covered,shadow_event_hits=hit,refusals=refusals,actual_tonic_spent=tonic,observed=arm['observed'],required=arm['required'],max_error=arm['max_error'],actual_total_branch=l.spent,actual_old_prefix_bitwise=True,final_model_sha=model.pin(),actual_shared_owner_rollback_exact=True,wall_seconds=arm['wall_seconds'],physical_authority=False)
 assert tc==doc['physical_ticks'] and ts==doc['preview_ticks'];comp=compare(doc['arms']['gibbs_route'],doc['arms']['event_marginal']);assert eq(comp,doc['comparison']);out['comparison']=comp;out['full_route_pair_exact']=True;return out

def summarize(directory,cal_path,route_lock_path,event_lock_path):
 rl=json.loads(route_lock_path.read_text());c=calibrate(cal_path,rl);records=[audit(directory/f'{seed}.json',cal_path,route_lock_path,event_lock_path,c) for seed in SEEDS];comp=[r['comparison'] for r in records if 'comparison' in r];out=dict(fixed_owners=list(SEEDS),attempts=records,actual_attempted_owners=len(records),actual_full_route_pairs=len(comp),route_complete=sum(c['route_complete'] for c in comp),event_complete=sum(c['event_complete'] for c in comp),strict_full_route_benefit=sum(c['strict_full_route_benefit'] for c in comp),completion_regressions=sum(c['completion_regression'] for c in comp),physical_ticks=sum(r['physical_ticks'] for r in records),preview_ticks=sum(r['preview_ticks'] for r in records),qualified_small_cohort=bool(len(comp)==3 and sum(c['strict_full_route_benefit'] for c in comp)>=2 and not any(c['completion_regression'] for c in comp)),physical_authority=False,energy_authority=False,production_activation=False);return dict(out,sha=digest(out))
if __name__=='__main__':
 p,cal,rl,el=map(Path,sys.argv[1:]);print(json.dumps(summarize(p,cal,rl,el) if p.is_dir() else audit(p,cal,rl,el),indent=2))
