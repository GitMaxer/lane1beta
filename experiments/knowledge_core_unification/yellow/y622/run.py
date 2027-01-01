"""Prospective full-route event-vs-route nomination, locked Y606 prior.
One pre-shadow nominal whole-fact nominee; no fallback except actual stock
no-drive. Shadow-label update only after actual committed current tick.
"""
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
from experiments.knowledge_core_unification.yellow.y611.prior import proposal_panel,verify_binding
from experiments.knowledge_core_unification.yellow.y622.tape import MarkovTape
from experiments.knowledge_core_unification.yellow.y622.markov import validate_attempts
from experiments.knowledge_core_unification.yellow.y611.qualification import stock_stage,qualify,TICK_CAP,TOTAL_CAP
SEEDS=(28701,28703,28707);HISTORY=128;ARMS=('single','double');ORDERS={28701:('single','double'),28703:('double','single'),28707:('single','double')};PHASES=('shadow','stock_probe','active_preview','committed')

def compare(single,double):
 c0=single['status']=='qualified_complete_field';c1=double['status']=='qualified_complete_field';a=single['counts'];b=double['counts'];out=dict(status='both_complete' if c0 and c1 else 'double_only_complete' if c1 else 'single_only_complete' if c0 else 'both_refused',single_complete=c0,double_complete=c1,single_committed=a['committed'],double_committed=b['committed'],single_speculative=sum(a[k] for k in PHASES[:-1]),double_speculative=sum(b[k] for k in PHASES[:-1]),single_actual_qualified=single['source_commits'],double_actual_qualified=double['source_commits'],single_attempted_nominees=single['nomination_count'],double_attempted_nominees=double['nomination_count'],double_alternate_attempts=double['alternate_attempts'],double_alternate_success=double['alternate_success'],both_complete_cost_comparison=c0 and c1,strict_full_route_benefit=False,completion_regression=bool(c0 and not c1),physical_authority=False,energy_authority=False)
 if c0 and c1:
  x,y=F(*single['final_ledger']['spent']),F(*double['final_ledger']['spent']);out.update(single_actual_branch=single['final_ledger']['spent'],double_actual_branch=double['final_ledger']['spent'],single_actual_tonic_units=single['actual_tonic_spent'],double_actual_tonic_units=double['actual_tonic_spent'],actual_committed_tick_saving=a['committed']-b['committed'],actual_branch_saving_units=int((x-y)*2**22),actual_tonic_saving_units=single['actual_tonic_spent']-double['actual_tonic_spent'],strict_full_route_benefit=bool(b['committed']<a['committed'] and y<=x and double['actual_tonic_spent']<=single['actual_tonic_spent']))
 elif c1 and not c0:out['strict_full_route_benefit']=True
 return out

def common_prefix(a,b):
 rows=0;shared_actual=0;divergence=None
 for x,y in zip(a['records'],b['records']):
  if not eq(x['current'],y['current']):break
  need(eq(x['panel'],y['panel']) and x['nomination']['model_before_sha']==y['nomination']['model_before_sha'] and eq(x['nomination']['ordered'],y['nomination']['ordered']) and x['shadow']['sha']==y['shadow']['sha'],'identical actual common-root prior panel, ordered shortlist and stock shadow')
  if x['attempts'] or y['attempts']:need(x['attempts'] and y['attempts'] and eq(x['attempts'][0],y['attempts'][0]),'same-root primary physical probe and refusal/qualification exact')
  rows+=1
  if digest(x['actual'])==digest(y['actual']):shared_actual+=1
  else:
   need(x['selected_kind']=='committed_stock_no_drive' and y['selected_kind']=='committed_source_bound_candidate' and y['selected_order']==1,'first actual divergence only presealed alternative after original refusal');divergence=x['tick'];break
 return dict(common_current_roots=rows,common_exact_actual=shared_actual,first_alternative_divergence_tick=divergence,physical_authority=False)

def run_arm(core,q,m,h0,l,p,s,cc,mp,trees,trees_raw,x,cur0,base_tape,mode,arm,save,checkpoint):
 limit=1 if mode=='single' else 2;tape=base_tape.clone();need(eq(scope_state(core,q,m),cur0) and tape.pin()==base_tape.pin() and tape.last_tick==cur0['clock'][0],'same shared physical root and independent locked predictor state');arm.update(start_scope=cur0,start_ledger=asdict(l),start_plan=asdict(p),start_mapping=mp,start_model_sha=tape.pin(),status='running',records=[],actual_tonic_spent=0,source_commits=0,nomination_count=0,sealed_nominee_count=0,route_covered=0,shadow_event_hits=0,alternate_attempts=0,alternate_success=0,stock_shadow_updates=0,counterfactual_shadow_updates=0,refusals={});cnt=arm['counts'];wall=time.perf_counter();save()
 try:
  while True:
   v,seen=validate(q,m,l)
   if np.array_equal(seen,q.packet.h()>0):arm['status']='qualified_complete_field';break
   if l.next_tick>l.start_tick+l.max_ticks:arm['status']='global_absolute_horizon_refusal';break
   if unpair(l.spent)==unpair(l.budget):arm['status']='global_represented_budget_refusal';break
   if s.status!='running':arm['status']='current_plan_terminal_refusal';break
   bound=suffix(q,m,l,trees,p,s,cc,mp);cur=scope_state(core,q,m);safe=safety(chemistry(core));need(cur['clock']==[l.next_tick-1]*2 and cur['weight']==cur0['weight'] and q.validate(m).payload==h0 and tape.last_tick==l.next_tick-1 and getattr(core,'external_sleep_phase_fn',None) is None,'actual current same h/learned root/clock/model chronology')
   if cur['resource']['phase']!='awake' or not any(safe):arm['status']='natural_phase_or_all_zones_unsafe_refusal';break
   require_quiescent_prediction_credit(core.spiking_language_loop,'Y611 pre-shadow source nomination');panel=proposal_panel(q,m,l,trees,safe);nom=tape.nominate_shortlist(cur['resource'],panel,cur,limit);row=dict(tick=l.next_tick,current=cur,safe=list(safe),pre_suffix=bound,pre_ledger_seal=l.seal,plan_sha=p.identity,panel=panel,nomination=nom,spent_tonic_before=arm['actual_tonic_spent'],status='nomination_sealed_before_shadow',attempts=[]);arm['records'].append(row);save()
   allowed=nom['ordered'][:limit];arm['sealed_nominee_count']+=len(allowed);shadow=rollback_preview(core,q,m,p,s,cc,x,propose(p,s,safe,(),'correct'),cur,'shadow',cnt,checkpoint);route=tuple(shadow['raw']['receipt']['frame']['active']);ev=events(shadow['raw']['receipt']['frame'],l.next_tick,4,2);row.update(shadow=shadow,route=list(route),stock_shadow_event=list(ev));save();selected_receipt=shadow;chosen=(p,s,cc,mp,bound);pr=None;kind='committed_stock_no_drive';reason=panel['status'] if panel['status']!='complete_nominal_proposal_panel' else 'no_exact_nominal_proposal';proposal=None;selected_child=None
   for child in allowed:
    c=child['selected'];z=c['zone'];attempt=dict(nomination_sha=child['sha'],zone=z,route_covered=z in route,shadow_event_hit=bool(ev[z]),status='screen_pending');row['attempts'].append(attempt);arm['nomination_count']+=1;arm['alternate_attempts']+=int(child['order_index']==1);arm['route_covered']+=int(z in route);arm['shadow_event_hits']+=int(ev[z]);save()
    if z not in route:attempt['status']='route_unavailable';reason='route_unavailable';save();continue
    try:built,pp,st,bnd=verify_binding(q,m,l,trees,safe,route,cur,panel,child)
    except ValueError as ex:
     if str(ex) not in ('actual route complete exact region required','identical before-route structural candidate under actual route, no substitution'):raise
     reason='actual_route_exact_binding_refusal';attempt.update(status=reason,binding_refusal=str(ex));save();continue
    codes,mapping=built['codecs'],built['mapping'];attempt.update(bound_plan=asdict(pp),bound_mapping=mapping,bound_suffix=bnd,built_sha=built['sha']);decision=propose(pp,st,safe,(z,),'correct');stock=rollback_preview(core,q,m,pp,st,codes,x,decision,cur,'stock_probe',cnt,checkpoint,probe_stock=True);attempt['stock_probe']=stock;save();stage=stock_stage(child,stock,cur,pp,st,codes,trees_raw,safe,route,arm['actual_tonic_spent']);attempt['conditional_stage']=stage;save();active=None
    if stage['admitted_to_exact_preview'] and stage['local_minimum_units']>0:active=rollback_preview(core,q,m,pp,st,codes,x,decision,cur,'active_preview',cnt,checkpoint,stage['prepared']);attempt['active_preview']=active;save()
    candidate,proof=qualify(child,stock,stage,active,cur,pp,st,codes,trees_raw,safe,route,arm['actual_tonic_spent']);attempt.update(proof=proof,candidate_sha=candidate['sha'],status='preview_qualified' if proof['qualified'] else 'preview_refused');reason=stage['status'] if not stage['admitted_to_exact_preview'] else proof['status'];save()
    if proof['qualified']:
     selected_receipt=candidate;chosen=(pp,st,codes,mapping,bnd);pr=stage['prepared'] if proof['execution_kind']=='joint' else None;kind='committed_source_bound_candidate';reason='qualified_actual_nominated_candidate';proposal=c;selected_child=child;break
   need(eq(validate_attempts(nom,row['attempts'],route),selected_child),'ordered presealed shortlist custody before actual commit')
   pp,st,codes,mapping,bnd=chosen;sub=(proposal['zone'],) if kind=='committed_source_bound_candidate' else ();row.update(selected_kind=kind,selected_order=selected_child['order_index'] if selected_child else None,selected_preview_sha=selected_receipt['sha'],reason=reason);save();need(eq(scope_state(core,q,m),cur),'complete exact owner before separate actual current selected commit');require_quiescent_prediction_credit(core.spiking_language_loop,'Y611 one actual physical current commit');decision=propose(pp,st,safe,sub,'correct');sc=Scope(**selected_receipt['scope']);_,actual=execute_current(core,q,m,codes,pp,st,x,decision,sc,'committed',cnt,checkpoint,pr,bool(sub and pr is None),cur['resource']);row['actual']=actual;row['actual_scope']=dict(owner_sha=sc.owner_sha,root_sha=sc.root_sha,tick=sc.tick,action_sha=sc.action_sha);save()
   need(digest(actual)==selected_receipt['sha'] and (all(actual['receipt']['qualified'][z] for z in sub) if sub else not any(actual['receipt']['qualified'])),'actual independently committed current raw parity; no further action after actual mismatch')
   actual_units=actual['actual_tonic_units'];need(type(actual_units) is int and 0<=actual_units<=TICK_CAP and arm['actual_tonic_spent']+actual_units<=TOTAL_CAP and (actual_units==0 if not sub else True),'actual cumulative native committed tonic ledger unchanged cap');arm['actual_tonic_spent']+=actual_units;save()
   after,ns,cust=advance(q,m,l,trees,pp,st,codes,mapping,actual['receipt'],row['actual_scope'],cur['owner_sha'],cur['root_sha'],route,safe,bnd)
   if sub:need(cust['full_requested'] and cust['actual_added_count']==panel['requested_coordinates'] and cust['actual_added_sha']==panel['requested_facts_sha'] and F(*cust['actual_spent'])*2**22==proposal['current_mass_units'],'exact originally nominated literal whole factual support, actual represented branch');arm['source_commits']+=1;arm['alternate_success']+=int(selected_child['order_index']==1)
   else:need(cust['actual_added_count']==0 and F(*cust['actual_spent'])==0,'actual neutral no-drive only');arm['refusals'][reason]=arm['refusals'].get(reason,0)+1
   update=tape.advance_shortlist_after_commit(nom,row['attempts'],shadow,actual,selected_receipt['sha'],cust);arm['stock_shadow_updates']+=1;arm['counterfactual_shadow_updates']+=int(kind=='committed_source_bound_candidate');row.update(custody=cust,post_ledger=asdict(after),post_state=asdict(ns),model_update=update,actual_tonic_spent=arm['actual_tonic_spent'],status='actual_committed_then_stock_shadow_update');l,p,s,cc,mp=after,pp,ns,codes,mapping;save()
  finalv,finals=validate(q,m,l);need(q.validate(m).payload==h0 and learned(core)==cur0['weight'] and tape.last_tick==l.next_tick-1 and tape.pending is None,'final immutable factual h/learned/model chronology');arm.update(final_ledger=asdict(l),observed=int(finals.sum()),required=int((q.packet.h()>0).sum()),max_error=float(np.max(abs(finalv-q.packet.h()))),final_scope=scope_state(core,q,m),final_model_sha=tape.pin());save()
 finally:arm['wall_seconds']=time.perf_counter()-wall;save()

def run(seed,assets,directory,cal_path,route_lock_path,event_lock_path):
 need(seed in SEEDS,'predeclared fresh fixed owner');out=directory/f'{seed}.json';need(not out.exists(),'one fixed owner attempt, no replacement or retry');d=dict(seed=seed,status='running',scope='actual source-free128 shared history then whole-route presealed Markov K1 vs K2 alternatives, no new nomination after shadow',physical_ticks=0,preview_ticks=0,training_ticks=0,warmup_ticks=0,history_ticks=0,arms={});core=None;history_file=directory/f'{seed}.history.jsonl'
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
  need(d['warmup_ticks']==8,'fixed actual warmup');trees=tuple(c.dendrite for c in core.moe_cortex.columns);caps=tuple(len(valid(t)) for t in trees);trees_raw=[dict(w_syn=packed(t.w_syn),mask=packed(t.mask),cascade=packed(t.w_branch_cascade),d=t.d,k=t.k,enable_deep_7level=bool(t.enable_deep_7level)) for t in trees];w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);name=sorted(w.states)[1];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));h0=q.validate(m).payload;wt=learned(core);cfg=asdict(core.chemistry.physiology_cfg);initial=chemistry(core);g=choose(q.packet.h()>0,caps,safety(initial),active_cap=2);cc0,p0=build(q,m,g,trees,budget_multiple=1.);mp0=dict(facet_zone=g.facet_zone,facet_offset=g.facet_offset);need(p0.nominal==p0.budget,'immutable one nominal branch global budget');initial_resource=resource_state(core);tape=MarkovTape(rw,rb,ew,clocks(core)[0]);d.update(source=name,source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,capacities=caps,trees=trees_raw,weight=wt,tree_pins=[BranchCodec.pin(t) for t in trees],initial_chemistry=initial,initial_resource=initial_resource,initial_clock=list(clocks(core)),initial_model_sha=tape.pin(),phys_cfg=cfg,geometry=asdict(g),plan=asdict(p0),mapping=mp0);save();x=core.compute_stimulus_vec64(core.encode_text(PROMPT));d['stimulus']=packed(x);save()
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
   d['arm_order']=ORDERS[seed];save()
   for mode in ORDERS[seed]:
    arm=dict(mode=mode,counts={k:0 for k in PHASES});d['arms'][mode]=arm;save()
    try:run_arm(core,q,m,h0,l,p0,s,cc0,mp0,trees,trees_raw,x,cur0,tape,mode,arm,save,checkpoint)
    finally:core.load_runtime_state(baseline,remove_missing_attributes=True,_transactional=False);arm['shared_owner_rollback_exact']=eq(scope_state(core,q,m),cur0);save();need(arm['shared_owner_rollback_exact'],'same complete shared native owner rollback between full routes')
   d['comparison']=compare(d['arms']['single'],d['arms']['double']);d['common_prefix']=common_prefix(d['arms']['single'],d['arms']['double']);d['status']='complete_paired_attempt';save()
  d['prepared_rest_rollback_exact']=eq(scope_state(core,q,m),rest);save();need(d['prepared_rest_rollback_exact'],'ordinary complete shared prepared owner rollback')
 except BaseException as ex:d.update(status='engineering_failure',error=type(ex).__name__+': '+str(ex));save();raise
 finally:
  if core is not None:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--cal',type=Path,required=True);p.add_argument('--lock',type=Path,required=True);p.add_argument('--event-lock',type=Path,required=True);a=p.parse_args();a.directory.mkdir(parents=True,exist_ok=True);run(a.seed,a.assets,a.directory,a.cal,a.lock,a.event_lock)
