"""Fixed prospective Y625 original event route vs same rank typed numeric rescue."""
import argparse,json,random,time
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
from fractions import Fraction as F
import numpy as np,torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed
from experiments.knowledge_core_unification.yellow.y434.calibration import clocks
from experiments.knowledge_core_unification.yellow.y448.run import frame,learned
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpair
from experiments.knowledge_core_unification.yellow.y508.capture import warm,freeze
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,propose,events
from experiments.knowledge_core_unification.yellow.y558.run import chemistry,safety,PROMPT
from experiments.knowledge_core_unification.yellow.y558.audit import eq
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,validate
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y584.resources import state as resource_state,install_load_observer,transition as resource_transition
from experiments.knowledge_core_unification.yellow.y591.phys import pools
from experiments.knowledge_core_unification.yellow.y593.native import execute_current
from experiments.knowledge_core_unification.yellow.y593.run import scope_state
from experiments.knowledge_core_unification.yellow.y596.run import rollback_preview
from experiments.knowledge_core_unification.yellow.y561.staged import Scope
from experiments.knowledge_core_unification.yellow.y590.frontier import need
from experiments.knowledge_core_unification.yellow.y600.custody import suffix,advance
from experiments.knowledge_core_unification.yellow.y604.archive import calibrate
from experiments.knowledge_core_unification.yellow.y605.score import EVENT_LOCK
from experiments.knowledge_core_unification.yellow.y598.score import LOCK
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from experiments.knowledge_core_unification.yellow.y611.prior import ModelTape,proposal_panel,verify_binding,MODES
from experiments.knowledge_core_unification.yellow.y611.qualification import stock_stage,qualify,TICK_CAP,TOTAL_CAP
from experiments.knowledge_core_unification.yellow.y593.run import native_root
from experiments.knowledge_core_unification.yellow.y434.calibration import rng_pin
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y623.authority import prepare as prepare_typed,append as append_typed
from .native import execute_typed
from .policy import SEEDS,ARMS,PHASES,numeric_trigger,typed_nomination,compare
HISTORY=128

def typed_preview(core,q,m,p,s,cs,x,d,current,phase,counter,checkpoint,proof,prepared=None,probe=False):
 life=core.life;snap=life.export_tick_snapshot(core);need(data_sha256(snap)==current['root_sha'] and eq(scope_state(core,q,m),current),'same complete current owner before actual typed candidate preview');scope=Scope(current['owner_sha'],current['root_sha'],d['sha'],d['tick'],4,'observed_current');require_quiescent_prediction_credit(core.spiking_language_loop,'Y621 actual same-current explicit typed candidate preview')
 try:_,raw=execute_typed(core,q,m,cs,p,s,x,d,scope,phase,counter,checkpoint,proof,prepared,probe,current['resource'])
 finally:life.restore_tick_snapshot(core,snap)
 restored=dict(root_sha=native_root(core),rng=rng_pin(),clock=list(clocks(core)),resource_sha=scope_state(core,q,m)['resource']['sha'],same_life=core.life is life);need(restored==dict(root_sha=current['root_sha'],rng=current['rng'],clock=current['clock'],resource_sha=current['resource']['sha'],same_life=True) and eq(scope_state(core,q,m),current),'exact preview native root including full same-run owner/RNG/clock/resources rollback');o=dict(scope=asdict(scope),raw=raw,sha=digest(raw),restored=restored,physical_authority=False);checkpoint(dict(phase=phase,receipt=o));return o


def run_arm(core,q,m,h0,l,p,s,cc,mp,trees,trees_raw,x,cur0,base_tape,mode,arm,save,checkpoint):
 tape=base_tape.clone();need(mode in ARMS and eq(scope_state(core,q,m),cur0) and tape.pin()==base_tape.pin() and tape.last_tick==cur0['clock'][0],'same shared physical root and independent locked event predictor');arm.update(start_scope=cur0,start_ledger=asdict(l),start_plan=asdict(p),start_mapping=mp,start_model_sha=tape.pin(),status='running',records=[],actual_tonic_spent=0,source_commits=0,nomination_count=0,route_covered=0,shadow_event_hits=0,stock_shadow_updates=0,counterfactual_shadow_updates=0,refusals={},numeric_refusals=0,typed_attempts=0,typed_nominal=0,typed_commits=0,typed_refusals={});cnt=arm['counts'];wall=time.perf_counter();save()
 try:
  while True:
   v,seen=validate(q,m,l)
   if np.array_equal(seen,q.packet.h()>0):arm['status']='qualified_complete_field';break
   if l.next_tick>l.start_tick+l.max_ticks:arm['status']='global_absolute_horizon_refusal';break
   if unpair(l.spent)==unpair(l.budget):arm['status']='global_represented_budget_refusal';break
   if s.status!='running':arm['status']='current_plan_terminal_refusal';break
   bound=suffix(q,m,l,trees,p,s,cc,mp);cur=scope_state(core,q,m);safe=safety(chemistry(core));need(cur['clock']==[l.next_tick-1]*2 and cur['weight']==cur0['weight'] and q.validate(m).payload==h0 and tape.last_tick==l.next_tick-1 and getattr(core,'external_sleep_phase_fn',None) is None,'actual source h/learned root/clock/model chronology')
   if cur['resource']['phase']!='awake' or not any(safe):arm['status']='natural_phase_or_all_zones_unsafe_refusal';break
   require_quiescent_prediction_credit(core.spiking_language_loop,'Y625 pre-shadow original source nomination');panel=proposal_panel(q,m,l,trees,safe);nom=tape.nominate(cur['resource'],panel,cur,'event_marginal');row=dict(tick=l.next_tick,current=cur,safe=list(safe),pre_suffix=bound,pre_ledger_seal=l.seal,plan_sha=p.identity,panel=panel,nomination=nom,spent_tonic_before=arm['actual_tonic_spent'],status='nomination_sealed_before_shadow',numeric_trigger=False);arm['records'].append(row);save()
   proposal=nom['selected'];shadow=rollback_preview(core,q,m,p,s,cc,x,propose(p,s,safe,(),'correct'),cur,'shadow',cnt,checkpoint);route=tuple(shadow['raw']['receipt']['frame']['active']);ev=events(shadow['raw']['receipt']['frame'],l.next_tick,4,2);row.update(shadow=shadow,route=list(route),stock_shadow_event=list(ev));save();selected_receipt=shadow;chosen=(p,s,cc,mp,bound);pr=None;kind='committed_stock_no_drive';execution='original_no_drive';reason=panel['status'] if proposal is None and panel['status']!='complete_nominal_proposal_panel' else 'no_exact_nominal_proposal' if proposal is None else 'route_unavailable';bundle=None;obs=None;typed_stock_original=None
   if proposal is not None:
    arm['nomination_count']+=1;z=proposal['zone'];arm['route_covered']+=int(z in route);arm['shadow_event_hits']+=int(ev[z]);row['nominated_zone']=z;row['route_covered']=z in route;row['shadow_event_hit']=ev[z];save()
    if z in route:
     try:built,pp,st,bnd=verify_binding(q,m,l,trees,safe,route,cur,panel,nom)
     except ValueError as ex:
      if str(ex) not in ('actual route complete exact region required','identical before-route structural candidate under actual route, no substitution'):raise
      reason='actual_route_exact_binding_refusal';row['binding_refusal']=str(ex);save()
     else:
      codes,mapping=built['codecs'],built['mapping'];row.update(bound_plan=asdict(pp),bound_mapping=mapping,bound_suffix=bnd,built_sha=built['sha']);decision=propose(pp,st,safe,(z,),'correct');stock=rollback_preview(core,q,m,pp,st,codes,x,decision,cur,'stock_probe',cnt,checkpoint,probe_stock=True);row['stock_probe']=stock;save();stage=stock_stage(nom,stock,cur,pp,st,codes,trees_raw,safe,route,arm['actual_tonic_spent']);row['conditional_stage']=stage;save();active=None
      if stage['admitted_to_exact_preview'] and stage['local_minimum_units']>0:active=rollback_preview(core,q,m,pp,st,codes,x,decision,cur,'active_preview',cnt,checkpoint,stage['prepared']);row['active_preview']=active;save()
      candidate,proof=qualify(nom,stock,stage,active,cur,pp,st,codes,trees_raw,safe,route,arm['actual_tonic_spent']);row['candidate_proof']=proof;reason=stage['status'] if not stage['admitted_to_exact_preview'] else proof['status'];save()
      if proof['qualified']:
       selected_receipt=candidate;chosen=(pp,st,codes,mapping,bnd);pr=stage['prepared'] if proof['execution_kind']=='joint' else None;kind='committed_source_bound_candidate';execution='ordinary_original_candidate';reason='qualified_actual_nominated_candidate'
      elif numeric_trigger(nom,stock,stage):
       row['numeric_trigger']=True;arm['numeric_refusals']+=1;save()
       if mode=='event_typed_rescue':
        arm['typed_attempts']+=1;bundle,obs=prepare_typed(q,m,l,trees,pp,st,codes,mapping,cur,safe,route,stock,trees_raw);row['typed_observation']=obs;save();typed_reason=obs['status'];typed_stock_original=stock
        if bundle is not None:
         arm['typed_nominal']+=1;pn,sn,cn,tp=bundle['plan'],bundle['state'],bundle['codecs'],bundle['proof'];tn=typed_nomination(nom,bundle,cur);row.update(typed_nomination=tn,typed_map=bundle['typed'],typed_plan=asdict(pn),typed_proof=tp);save();td=propose(pn,sn,safe,(z,),'correct');ts=typed_preview(core,q,m,pn,sn,cn,x,td,cur,'typed_stock_probe',cnt,checkpoint,tp,probe=True);row['typed_stock_probe']=ts;save();tg=stock_stage(tn,ts,cur,pn,sn,cn,trees_raw,safe,route,arm['actual_tonic_spent']);row['typed_conditional_stage']=tg;save();ta=None
         if tg['admitted_to_exact_preview'] and tg['local_minimum_units']>0:ta=typed_preview(core,q,m,pn,sn,cn,x,td,cur,'typed_active_preview',cnt,checkpoint,tp,tg['prepared']);row['typed_active_preview']=ta;save()
         tc,tq=qualify(tn,ts,tg,ta,cur,pn,sn,cn,trees_raw,safe,route,arm['actual_tonic_spent']);row['typed_candidate_proof']=tq;typed_reason=tg['status'] if not tg['admitted_to_exact_preview'] else tq['status'];save()
         if tq['qualified']:
          selected_receipt=tc;chosen=(pp,st,codes,mapping,bnd);pr=tg['prepared'] if tq['execution_kind']=='joint' else None;kind='committed_source_bound_candidate';execution='typed_numeric_rescue';reason='qualified_same_nominee_typed_numeric_rescue'
        if execution!='typed_numeric_rescue':arm['typed_refusals'][typed_reason]=arm['typed_refusals'].get(typed_reason,0)+1;row['typed_refusal_reason']=typed_reason;save()
   pp,st,codes,mapping,bnd=chosen;sub=(proposal['zone'],) if kind=='committed_source_bound_candidate' else ();row.update(selected_kind=kind,execution=execution,selected_preview_sha=selected_receipt['sha'],reason=reason);save();need(eq(scope_state(core,q,m),cur),'complete exact current owner before independently actual selected commit');require_quiescent_prediction_credit(core.spiking_language_loop,'Y625 one actual physical current commit');sc=Scope(**selected_receipt['scope'])
   if execution=='typed_numeric_rescue':
    pn,sn,cn,tp=bundle['plan'],bundle['state'],bundle['codecs'],bundle['proof'];td=propose(pn,sn,safe,sub,'correct');_,actual=execute_typed(core,q,m,cn,pn,sn,x,td,sc,'committed',cnt,checkpoint,tp,pr,pr is None,cur['resource'])
   else:
    decision=propose(pp,st,safe,sub,'correct');_,actual=execute_current(core,q,m,codes,pp,st,x,decision,sc,'committed',cnt,checkpoint,pr,bool(sub and pr is None),cur['resource'])
   row['actual']=actual;row['actual_scope']=dict(owner_sha=sc.owner_sha,root_sha=sc.root_sha,tick=sc.tick,action_sha=sc.action_sha);save();need(digest(actual)==selected_receipt['sha'] and (all(actual['receipt']['qualified'][z] for z in sub) if sub else not any(actual['receipt']['qualified'])),'actual independently selected raw parity; no further action after actual mismatch')
   actual_units=actual['actual_tonic_units'];need(type(actual_units) is int and 0<=actual_units<=TICK_CAP and arm['actual_tonic_spent']+actual_units<=TOTAL_CAP and (actual_units==0 if not sub else True),'actual cumulative native committed tonic ledger unchanged cap');arm['actual_tonic_spent']+=actual_units;save()
   if execution=='typed_numeric_rescue':
    after,continuation,cust=append_typed(q,m,l,trees,pp,st,codes,mapping,bundle,obs,actual,row['actual_scope'],typed_stock_original,cur,safe,route,trees_raw);need(cust['actual_new_count']==panel['requested_coordinates'] and cust['actual_new_facts_sha']==panel['requested_facts_sha'] and F(*cust['actual_spent'])*2**22==bundle['typed']['new_current_units']<=proposal['current_mass_units'],'exact same original nominated literal whole facet and actual typed represented dose');arm['source_commits']+=1;arm['typed_commits']+=1;row['standard_residual']=dict(plan=asdict(continuation['plan']),state=asdict(continuation['state']),mapping=continuation['mapping'],suffix=continuation['suffix']) if continuation else None
    if continuation:np_,ns,nc,nm=continuation['plan'],continuation['state'],continuation['codecs'],continuation['mapping']
    else:np_,ns,nc,nm=pp,st,codes,mapping # terminal before future suffix, no fake standard state transition
   else:
    after,ns,cust=advance(q,m,l,trees,pp,st,codes,mapping,actual['receipt'],row['actual_scope'],cur['owner_sha'],cur['root_sha'],route,safe,bnd);np_,nc,nm=pp,codes,mapping
    if sub:need(cust['full_requested'] and cust['actual_added_count']==panel['requested_coordinates'] and cust['actual_added_sha']==panel['requested_facts_sha'] and F(*cust['actual_spent'])*2**22==proposal['current_mass_units'],'exact original nominated literal whole facts and actual branch dose');arm['source_commits']+=1
    else:need(cust['actual_added_count']==0 and F(*cust['actual_spent'])==0,'actual neutral no-drive only');arm['refusals'][reason]=arm['refusals'].get(reason,0)+1
   update=tape.advance_after_commit(nom,shadow,actual,selected_receipt['sha'],kind);arm['stock_shadow_updates']+=1;arm['counterfactual_shadow_updates']+=int(kind=='committed_source_bound_candidate');row.update(custody=cust,post_ledger=asdict(after),post_state=asdict(ns) if execution!='typed_numeric_rescue' or continuation is not None else None,post_state_kind='ordinary_original_transition' if execution!='typed_numeric_rescue' else 'ordinary_residual_epoch' if continuation else 'terminal_no_standard_state_advance',model_update=update,actual_tonic_spent=arm['actual_tonic_spent'],status='actual_committed_then_stock_shadow_update');l,p,s,cc,mp=after,np_,ns,nc,nm;save()
  finalv,finals=validate(q,m,l);need(q.validate(m).payload==h0 and learned(core)==cur0['weight'] and tape.last_tick==l.next_tick-1 and tape.pending is None,'final immutable source h/learned/model chronology');arm.update(final_ledger=asdict(l),observed=int(finals.sum()),required=int((q.packet.h()>0).sum()),max_error=float(np.max(abs(finalv-q.packet.h()))),final_scope=scope_state(core,q,m),final_model_sha=tape.pin());save()
 finally:arm['wall_seconds']=time.perf_counter()-wall;save()

def run(seed,assets,directory,cal_path,route_lock_path,event_lock_path):
 need(seed in SEEDS,'predeclared fresh fixed owner');out=directory/f'{seed}.json';need(not out.exists(),'one fixed owner attempt, no replacement or retry');d=dict(seed=seed,status='running',scope='actual source-free128 shared history, same original event rank full route vs original event rank plus same-nominee numeric-zero-refusal typed rescue' ,physical_ticks=0,preview_ticks=0,training_ticks=0,warmup_ticks=0,history_ticks=0,arms={});core=None;history_file=directory/f'{seed}.history.jsonl'
 def save():
  d['physical_ticks']=d['training_ticks']+d['warmup_ticks']+d['history_ticks']+sum(a['counts']['committed'] for a in d['arms'].values());d['preview_ticks']=sum(sum(a['counts'][k] for k in PHASES[:-1]) for a in d['arms'].values());tmp=out.with_suffix('.partial');tmp.write_text(json.dumps(d,separators=(',',':'),allow_nan=False));tmp.replace(out)
 def checkpoint(raw):
  with (directory/f'{seed}.journal.jsonl').open('a') as f:f.write(json.dumps(raw,separators=(',',':'),allow_nan=False)+'\n')
  save()
 save()
 try:
  rl=json.loads(route_lock_path.read_text());el=json.loads(event_lock_path.read_text());seal,rw,rb,ew,eb=calibrate(cal_path,rl);need(digest(seal)==digest(el) and seal['seal']==EVENT_LOCK and rl['seal']==LOCK,'existing exact locked route/event CAL only');d.update(cal_seal=LOCK,event_cal_seal=EVENT_LOCK);save()
  torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
  for n,pin in ASSETS.items():need(sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin,'actual GPT2 assets')
  core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,128),speech_representation='coincidence',collect_telemetry=False);need(core.moe_cortex.n_columns==4 and core.moe_cortex.top_k_active==2,'actual native top2')
  t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')]
  try:core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'))
  finally:d['training_ticks']=clocks(core)[0]-t[0];save()
  need(d['training_ticks']==20,'fixed neutral training');freeze(core);t=clocks(core)
  try:d['warmup']=warm(core,PROMPT)
  finally:d['warmup_ticks']=clocks(core)[0]-t[0];save()
  need(d['warmup_ticks']==8,'fixed actual warmup');trees=tuple(c.dendrite for c in core.moe_cortex.columns);caps=tuple(len(valid(t)) for t in trees);trees_raw=[dict(w_syn=packed(t.w_syn),mask=packed(t.mask),cascade=packed(t.w_branch_cascade),d=t.d,k=t.k,enable_deep_7level=bool(t.enable_deep_7level)) for t in trees];w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);name=sorted(w.states)[1];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));h0=q.validate(m).payload;wt=learned(core);cfg=asdict(core.chemistry.physiology_cfg);initial=chemistry(core);g=choose(q.packet.h()>0,caps,safety(initial),active_cap=2);cc0,p0=build(q,m,g,trees,budget_multiple=1.);mp0=dict(facet_zone=g.facet_zone,facet_offset=g.facet_offset);need(p0.nominal==p0.budget,'immutable one nominal branch global budget');initial_resource=resource_state(core);tape=ModelTape(rw,rb,ew,clocks(core)[0]);d.update(source=name,source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,capacities=caps,trees=trees_raw,weight=wt,tree_pins=[BranchCodec.pin(t) for t in trees],initial_chemistry=initial,initial_resource=initial_resource,initial_clock=list(clocks(core)),initial_model_sha=tape.pin(),phys_cfg=cfg,geometry=asdict(g),plan=asdict(p0),mapping=mp0);save();x=core.compute_stimulus_vec64(core.encode_text(PROMPT));d['stimulus']=packed(x);save()
  boundary=False
  with history_file.open('x') as stream:
   for _ in range(HISTORY):
    pre=resource_state(core)
    if not all(safety(chemistry(core))):boundary=True;break
    history_pre=tape.prepare_history(pre);ctx,rows=install_load_observer(core);t=clocks(core)
    try:
     with ctx:o=core.life.tick(core,x,hippocampal_learning_override=False)
    finally:used=clocks(core)[0]-t[0];d['history_ticks']+=used;save()
    need(used==1,'one actual source-free history tick');post=resource_state(core);ff=[frame(f) for f in o.zone_event_frames];need(len(ff)==1 and len(rows)==1,'actual source-free history native frame/resource load');r=resource_transition(pre,post,rows[0],dict(tick=post['tick'],scope='actual_source_free_history'),ff[0]);dt=core.chemistry.last_inputs['dt_ms'];err=pools(pre,post,dt,cfg);upd=tape.commit_history(history_pre,ff[0]);stream.write(json.dumps(dict(pre=pre,post=post,resource=r,frame=ff[0],dt=dt,pool_error=err,history_pre=history_pre,model_update=upd),separators=(',',':'),allow_nan=False)+'\n');stream.flush()
  need(learned(core)==wt and q.validate(m).payload==h0,'source-free actual history immutable h/weights');d['history_sha']=sha256(history_file.read_bytes()).hexdigest();d['history_model_sha']=tape.pin();rest=scope_state(core,q,m);d['prepared_scope']=rest;save()
  if boundary or not all(safety(chemistry(core))) or d['history_ticks']!=HISTORY:d['status']='natural_history_admission_refusal';save();return
  with core.evaluation_context():
   cur0=scope_state(core,q,m);need(eq(cur0['resource'],rest['resource']) and cur0['clock']==rest['clock'] and tape.last_tick==cur0['clock'][0],'shared actual source-free state before independent full route arms');l=begin(q,m,cur0['clock'][0],p0.budget,p0.scale);s=start(p0,l.start_tick);d.update(shared_scope=cur0,shared_ledger=asdict(l),shared_model_sha=tape.pin());save();baseline=core.export_runtime_state()
   for mode in ARMS:
    arm=dict(mode=mode,counts={k:0 for k in PHASES});d['arms'][mode]=arm;save()
    try:run_arm(core,q,m,h0,l,p0,s,cc0,mp0,trees,trees_raw,x,cur0,tape,mode,arm,save,checkpoint)
    finally:core.load_runtime_state(baseline,remove_missing_attributes=True,_transactional=False);arm['shared_owner_rollback_exact']=eq(scope_state(core,q,m),cur0);save();need(arm['shared_owner_rollback_exact'],'same complete shared native owner rollback between full routes')
   d['comparison']=compare(d['arms']['original_event'],d['arms']['event_typed_rescue']);d['status']='complete_paired_attempt';save()
  d['prepared_rest_rollback_exact']=eq(scope_state(core,q,m),rest);save();need(d['prepared_rest_rollback_exact'],'ordinary complete shared prepared owner rollback')
 except BaseException as ex:d.update(status='engineering_failure',error=type(ex).__name__+': '+str(ex));save();raise
 finally:
  if core is not None:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--cal',type=Path,required=True);p.add_argument('--lock',type=Path,required=True);p.add_argument('--event-lock',type=Path,required=True);a=p.parse_args();a.directory.mkdir(parents=True,exist_ok=True);run(a.seed,a.assets,a.directory,a.cal,a.lock,a.event_lock)
