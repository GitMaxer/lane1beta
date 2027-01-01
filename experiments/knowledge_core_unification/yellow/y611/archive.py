"""Dry exact replay of previous actual Y606 three fresh owner current panels.
No native ticks and no invented fallback committed label in inactive arms."""
import json,sys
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
from experiments.knowledge_core_unification.yellow.y557.plan import build,start
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,validate
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y590.frontier import need
from experiments.knowledge_core_unification.yellow.y604.archive import calibrate
from experiments.knowledge_core_unification.yellow.y605.score import EVENT_LOCK
from experiments.knowledge_core_unification.yellow.y606.audit import audit as audit_y606
from experiments.knowledge_core_unification.yellow.y600.custody import advance
from .prior import ModelTape,proposal_panel,verify_binding,MODES
from .qualification import stock_stage,qualify
SEEDS=(28621,28623,28627)

def convert_archived_rollback(w,cur):
 """Previous Y606 explicitly verified exact whole current owner restore
 and stored bool, audit already independently passed. Translation is solely
 detached for replay of the newer receipt representation, not a new native
 observation or a weakening of prospective dict guard.
 """
 need(w['restored'] is True,'Y606 independently archived exact rollback proof');return dict(w,restored=dict(root_sha=cur['root_sha'],rng=cur['rng'],clock=cur['clock'],resource_sha=cur['resource']['sha'],same_life=True))

def run(raw_root,cal_path,route_lock_path,event_lock_path):
 route_lock=json.loads(route_lock_path.read_text());event_lock=json.loads(event_lock_path.read_text());seal,rw,rb,ew,eb=calibrate(cal_path,route_lock);need(digest(seal)==digest(event_lock) and seal['seal']==EVENT_LOCK,'exact locked event/route CAL weights local only');owners=[]
 for seed in SEEDS:
  path=raw_root/f'{seed}.json';prior=audit_y606(path,cal_path,route_lock_path,event_lock_path);d=json.loads(path.read_text());need(d['admission']=='current_panel','previous actual current panel');tape=ModelTape(rw,rb,ew,d['initial_clock'][0]);rows=[json.loads(line) for line in path.with_name(f'{seed}.history.jsonl').read_text().splitlines()]
  for r in rows:
   x=tape.prime(r['pre'],r['frame']);need(x['prediction_sha']==r['prediction_sha'],'exact previous committed source-free history model prediction and update')
  w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',d['source'],'patient'));tt=[tree(t) for t in d['trees']];g=choose(q.packet.h()>0,tuple(len(valid(t)) for t in tt),safety(d['initial_chemistry']),active_cap=2);cc0,p0=build(q,m,g,tt,budget_multiple=1.);cur=d['current_scope'];safe=safety(cur['resource']);l=begin(q,m,cur['clock'][0],p0.budget,p0.scale);panel=proposal_panel(q,m,l,tt,safe);need(eq(panel['candidates'],d['nominal_proposals']),'exact previous physical nominal offers before actual shadow');sh=convert_archived_rollback(d['shadow'],cur);route=tuple(sh['raw']['receipt']['frame']['active']);out=dict(seed=seed,raw_sha=prior['raw_sha'],history_sha=prior['history_sha'],history_rows=len(rows),same_prehistory_model_sha=tape.pin(),nominal_zones=[z['zone'] for z in panel['candidates']],actual_stock_route=list(route),modes={})
  for mode in MODES:
   arm=tape.clone();nom=arm.nominate(cur['resource'],panel,cur,mode);proposal=nom['selected'];z=proposal['zone'];need(z==d['picks']['event' if mode=='event_marginal' else 'gibbs'] and nom['prediction_sha']==d['prediction_sha'],'same Y606 pre-shadow nomination and all probability digest');a=d['arms'][str(z)];r=dict(nomination_exact=True,zone=z,route_covered=z in route,archived_status=a['status'],nomination_model_sha=nom['model_before_sha'],physical_authority=False)
   if z in route:
    built,p,s,bound=verify_binding(q,m,l,tt,safe,route,cur,panel,nom);need(eq(asdict(p),a['plan']) and built['sha']==a['built_sha'],'same actual archived route-bound plan')
    stock=convert_archived_rollback(a['stock_probe'],cur);stage=stock_stage(nom,stock,cur,p,s,built['codecs'],d['trees'],safe,route,0);need(eq(stage['prepared'],a['prepared']),'same actual archived conditional stock geometry and fixed caps');active=convert_archived_rollback(a['active_preview'],cur) if a.get('active_preview') is not None else None;c,proof=qualify(nom,stock,stage,active,cur,p,s,built['codecs'],d['trees'],safe,route,0);need(proof['qualified']==(a['status']=='qualified_actual'),'same actual archived current native qualifier; no new effect claim');r.update(conditional_minimum_units=stage['local_minimum_units'],actual_qualified=proof['qualified'])
    if proof['qualified']:
     actual=a['committed'];need(digest(actual)==c['sha'],'previous actual separate selected raw commitment exact');scope=actual['resource']['scope'];after,ns,receipt=advance(q,m,l,tt,p,s,built['codecs'],built['mapping'],actual['receipt'],dict(owner_sha=scope['owner_sha'],root_sha=scope['root_sha'],tick=scope['tick'],action_sha=scope['action_sha']),cur['owner_sha'],cur['root_sha'],route,safe,bound);v,se=validate(q,m,after);need(receipt['full_requested'] and receipt['actual_added_count']==a['observed'] and eq(after.spent,a['spent']),'exact original one-facet physical custody under new per-current ledger')
     update=arm.advance_after_commit(nom,sh,actual,c['sha'],'committed_source_bound_candidate');need(update['treated_events_used_for_training'] is False and update['model_before_sha']!=update['model_after_sha'],'actual shadow-only causal update after existing separate actual selected commitment');r.update(shadow_update_verified=True,treated_stock_label_difference=update['stock_event']!=update['committed_treated_event'],old_model_pin=update['model_before_sha'],new_model_pin=update['model_after_sha'],observed_literal_coords=receipt['actual_added_count'],actual_tonic_units=actual['actual_tonic_units'])
     exhausted=stock_stage(nom,stock,cur,p,s,built['codecs'],d['trees'],safe,route,6144);need(exhausted['remaining_tonic_units']==0 and (not exhausted['admitted_to_exact_preview'] if actual['actual_tonic_units']>0 else True),'hypothetical full prior cumulative dose remains hard cap, no new native claim');r['hypothetical_exhausted_cumulative_cap_refuses_positive_tonic']=bool(actual['actual_tonic_units']>0 and not exhausted['admitted_to_exact_preview'])
    else:r['shadow_update_verified']=False;r['reason']='no archived actual committed nominated candidate or fallback stock tick'
   else:need(a['status']=='route_unavailable','previous actual route unavailable');r.update(actual_qualified=False,shadow_update_verified=False,reason='archive did not separately commit actual no-drive fallback; no invented update')
   out['modes'][mode]=r
  owners.append(out)
 out=dict(previous_actual_owners=len(owners),source_free_actual_history_rows=sum(o['history_rows'] for o in owners),same_pre_shadow_nomination_checks=6,actual_committed_candidate_shadow_updates=sum(o['modes'][m]['shadow_update_verified'] for o in owners for m in MODES),uncommitted_nomination_no_update=sum(not o['modes'][m]['shadow_update_verified'] for o in owners for m in MODES),actual_shadow_treated_label_difference=sum(o['modes'][m].get('treated_stock_label_difference',False) for o in owners for m in MODES),owners=owners,additional_native_ticks=0,physical_authority=False);return dict(out,sha=digest(out))
if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
