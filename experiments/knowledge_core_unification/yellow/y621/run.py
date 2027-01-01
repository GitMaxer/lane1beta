"""One fixed repeated Y611 native current panel; experimental explicit typed map only."""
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
from experiments.knowledge_core_unification.yellow.y590.frontier import stamp,body
from experiments.knowledge_core_unification.yellow.y593.run import native_root
from experiments.knowledge_core_unification.yellow.y434.calibration import rng_pin
from ziwago.organism.trainer_handoff import data_sha256
from .lock import lock as make_lock,nominal,SEED,TICK
from .typed import build_typed,append_typed
from .native import execute_typed
from .replay_current import same_external_scope,probe_original,commit_original
HISTORY=128;PHASES=('shadow','stock_probe','active_preview','committed')
def typed_preview(core,q,m,p,s,cs,x,d,current,phase,counter,checkpoint,proof,prepared=None,probe=False):
 life=core.life;snap=life.export_tick_snapshot(core);need(data_sha256(snap)==current['root_sha'] and eq(scope_state(core,q,m),current),'same complete current owner before actual typed candidate preview');scope=Scope(current['owner_sha'],current['root_sha'],d['sha'],d['tick'],4,'observed_current');require_quiescent_prediction_credit(core.spiking_language_loop,'Y621 actual same-current explicit typed candidate preview')
 try:_,raw=execute_typed(core,q,m,cs,p,s,x,d,scope,phase,counter,checkpoint,proof,prepared,probe,current['resource'])
 finally:life.restore_tick_snapshot(core,snap)
 restored=dict(root_sha=native_root(core),rng=rng_pin(),clock=list(clocks(core)),resource_sha=scope_state(core,q,m)['resource']['sha'],same_life=core.life is life);need(restored==dict(root_sha=current['root_sha'],rng=current['rng'],clock=current['clock'],resource_sha=current['resource']['sha'],same_life=True) and eq(scope_state(core,q,m),current),'exact preview native root including full same-run owner/RNG/clock/resources rollback');o=dict(scope=asdict(scope),raw=raw,sha=digest(raw),restored=restored,physical_authority=False);checkpoint(dict(phase=phase,receipt=o));return o

def run(assets,directory,cal_path,route_lock_path,event_lock_path,archive_path,audit_path,mapping_archive_path,panel_lock_path):
 seed=SEED
 out=directory/f'{seed}.json';need(not out.exists(),'one fixed owner attempt, no replacement or retry');d=dict(seed=seed,status='running',scope='fixed repeated archived owner-current typed physical branch permutation only, no route efficacy' ,physical_ticks=0,preview_ticks=0,training_ticks=0,warmup_ticks=0,history_ticks=0,counts={k:0 for k in PHASES},prior=[]);core=None;history_file=directory/f'{seed}.history.jsonl'
 def save():
  d['physical_ticks']=d['training_ticks']+d['warmup_ticks']+d['history_ticks']+d['counts']['committed'];d['preview_ticks']=sum(d['counts'][k] for k in PHASES[:-1]);tmp=out.with_suffix('.partial');tmp.write_text(json.dumps(d,separators=(',',':'),allow_nan=False));tmp.replace(out)
 def checkpoint(raw):
  with (directory/f'{seed}.journal.jsonl').open('a') as f:f.write(json.dumps(raw,separators=(',',':'),allow_nan=False)+'\n')
  save()
 save()
 try:
  arch=json.loads(archive_path.read_text());lock=json.loads(panel_lock_path.read_text());body(lock);need(eq(make_lock(archive_path,audit_path,mapping_archive_path),lock),'immutable exact fixed archived lock');d['lock_sha']=lock['sha'];save()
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
  need(all(eq(d[k],arch[k]) for k in ('warmup','source','source_pin','h_sha','trees','weight','initial_chemistry','initial_resource','initial_clock','initial_model_sha','phys_cfg','geometry','plan','mapping','stimulus','tree_pins')),'exact archive native prep and frozen source/weights/tree/stimulus');boundary=False;archive_history=[json.loads(line) for line in archive_path.with_suffix('.history.jsonl').read_text().splitlines()];need(len(archive_history)==HISTORY,'actual archived exact 128 source-free history')
  with history_file.open('x') as stream:
   for j in range(HISTORY):
    pre=resource_state(core)
    if not all(safety(chemistry(core))):boundary=True;break
    history_pre=tape.prepare_history(pre);ctx,rows=install_load_observer(core);t=clocks(core)
    try:
     with ctx:o=core.life.tick(core,x,hippocampal_learning_override=False)
    finally:used=clocks(core)[0]-t[0];d['history_ticks']+=used;save()
    need(used==1,'one actual source-free history tick');post=resource_state(core);ff=[frame(f) for f in o.zone_event_frames];need(len(ff)==1 and len(rows)==1,'actual source-free history native frame/resource load');r=resource_transition(pre,post,rows[0],dict(tick=post['tick'],scope='actual_source_free_history'),ff[0]);dt=core.chemistry.last_inputs['dt_ms'];err=pools(pre,post,dt,cfg);upd=tape.commit_history(history_pre,ff[0]);ob=dict(pre=pre,post=post,resource=r,frame=ff[0],dt=dt,pool_error=err,history_pre=history_pre,model_update=upd);need(eq(ob,archive_history[j]),'exact archive actual pre-current source-free history/physical label/update');stream.write(json.dumps(ob,separators=(',',':'),allow_nan=False)+'\n');stream.flush()
  need(learned(core)==wt and q.validate(m).payload==h0,'source-free actual history immutable h/weights');d['history_sha']=sha256(history_file.read_bytes()).hexdigest();d['history_model_sha']=tape.pin();rest=scope_state(core,q,m);d['prepared_scope']=rest;save()
  need(not boundary and all(safety(chemistry(core))) and d['history_ticks']==HISTORY and d['history_sha']==lock['archive_history_sha'] and same_external_scope(rest,arch['prepared_scope']),'exact archive full history/current native prepared public root/RNG/clock/resources');d['archive_rest_owner_exact']=rest['owner_sha']==arch['prepared_scope']['owner_sha'];save()
  with core.evaluation_context():
   cur0=scope_state(core,q,m);need(same_external_scope(cur0,arch['shared_scope']) and tape.pin()==lock['archive_shared_model_sha'],'exact archived shared native source route scope and model');l=begin(q,m,cur0['clock'][0],p0.budget,p0.scale);s=start(p0,l.start_tick);d.update(shared_scope=cur0,shared_ledger=asdict(l),shared_model_sha=tape.pin(),archive_shared_owner_exact=cur0['owner_sha']==arch['shared_scope']['owner_sha']);p,cc,mp,tonic=p0,cc0,mp0,0;save()
   for arow in arch['arms']['event_marginal']['records']:
    if arow['tick']==TICK:break
    cur=scope_state(core,q,m);row=dict(tick=l.next_tick);d['prior'].append(row);save();pdata=probe_original(core,q,m,h0,l,p,s,cc,mp,trees,trees_raw,x,cur,tape,tonic,arow,d['counts'],checkpoint,row);l,p,s,cc,mp,tonic=commit_original(core,q,m,l,x,cur,tape,tonic,arow,d['counts'],checkpoint,row,pdata);save()
   cur=scope_state(core,q,m);need(l.next_tick==TICK and [x['tick'] for x in d['prior']]==lock['prior_actual_ticks'] and tonic==lock['prior_tonic_units'] and cur['root_sha']==lock['archive_current_root_sha'] and cur['rng']==lock['archive_current_rng'] and cur['clock']==lock['archive_current_clock'] and cur['resource']['sha']==lock['archive_current_resource_sha'] and tape.pin()==lock['archive_current_model_sha'] and l.measured['sha']==lock['old_measured_sha'] and l.seen['sha']==lock['old_seen_sha'] and eq(l.spent,lock['old_spent']) and eq(l.budget,lock['global_budget']),'exact locked initial current after reproduced nonempty native prefix');d.update(current_scope=cur,current_ledger=asdict(l),archive_current_owner_exact=cur['owner_sha']==lock['archive_current_owner_sha'],archive_current_ledger_seal_exact=l.seal==lock['old_ledger_seal'],prior_tonic_units=tonic);save();baseline=core.export_runtime_state();tape0=tape.clone()
   row=dict(tick=TICK);d['baseline']=row;save();pdata=probe_original(core,q,m,h0,l,p,s,cc,mp,trees,trees_raw,x,cur,tape,tonic,arow,d['counts'],checkpoint,row);need(pdata[3]=='committed_stock_no_drive' and row['reason']=='stock_branch_inverse_refusal' and pdata[-1] is not None,'fixed original genuine zero-dose numeric refusal');pp,st,codes,mapping,bnd,stock=pdata[-1];need(digest(stock['raw']['receipt']['deliveries'][1]['base'])==digest(arow['stock_probe']['raw']['receipt']['deliveries'][1]['base']) and pp.identity==lock['old_nominal_plan_sha'],'fixed original current exact base and plan');save()
   try:
    old,*_=commit_original(core,q,m,l,x,cur,tape,tonic,arow,d['counts'],checkpoint,row,pdata);need(old.measured==l.measured and old.seen==l.seen and old.spent==l.spent and row['actual']['actual_tonic_units']==0,'baseline actual stock no-drive persists previous physical field');save()
   finally:
    core.load_runtime_state(baseline,remove_missing_attributes=True,_transactional=False);row['current_rollback_exact']=eq(scope_state(core,q,m),cur);save();need(row['current_rollback_exact'],'same-run full owner restored after actual original no-drive')
   # Explicit typed candidate only, rederived from actually observed current original probe.
   tape=tape0;result,typed,_=nominal(q,l,trees,pp,mapping,codes,bnd,row,cur);need(typed['new_target']['sha']==lock['candidate_target_sha'] and typed['new_current_units']==typed['old_current_units']==lock['candidate_current_Q22_units'] and eq([{k:v for k,v in x.items() if k!='new_gain_exact'} for x in typed['entries']],lock['candidate_entries']),'fixed explicit alternate map/target/mass, no post-outcome candidate substitution');pn,sn,cn,proof=build_typed(q,m,l,trees,pp,st,codes,mapping,cur,tuple(row['safe']),tuple(row['route']),stock,typed);alt=dict(status='typed_nominal_only',typed=typed,typed_plan=asdict(pn),proof=proof,archive_typed_scope_sha_exact=typed['sha']==lock['candidate_typed_map_sha']);d['alternate']=alt;save();safe=tuple(row['safe']);route=tuple(row['route']);decision=propose(pn,sn,safe,(1,),'correct');nom=stamp(dict(kind='explicit_equal_nominal_typed_current_proposal_only',owner_sha=cur['owner_sha'],root_sha=cur['root_sha'],tick=TICK,selected=dict(zone=1,current_mass_units=typed['new_current_units']),physical_authority=False));alt['nomination']=nom
   try:
    sp=typed_preview(core,q,m,pn,sn,cn,x,decision,cur,'stock_probe',d['counts'],checkpoint,proof,probe=True);alt['stock_probe']=sp;save();stage=stock_stage(nom,sp,cur,pn,sn,cn,trees_raw,safe,route,tonic);alt['stage']=stage;save();act=None
    if stage['admitted_to_exact_preview'] and stage['local_minimum_units']>0:act=typed_preview(core,q,m,pn,sn,cn,x,decision,cur,'active_preview',d['counts'],checkpoint,proof,stage['prepared']);alt['active_preview']=act;save()
    selected,qual=qualify(nom,sp,stage,act,cur,pn,sn,cn,trees_raw,safe,route,tonic);alt['qualification']=qual;save()
    if qual['qualified']:
     need(eq(scope_state(core,q,m),cur),'same complete current owner before actual independent typed commit');sc=Scope(**selected['scope']);pr=stage['prepared'] if qual['execution_kind']=='joint' else None;_,actual=execute_typed(core,q,m,cn,pn,sn,x,decision,sc,'committed',d['counts'],checkpoint,proof,pr,qual['execution_kind']=='stock',cur['resource']);alt['actual']=actual;save();need(digest(actual)==selected['sha'] and 0<=actual['actual_tonic_units']<=TICK_CAP and tonic+actual['actual_tonic_units']<=TOTAL_CAP,'actual independent typed raw parity and immutable tonic cap');scope=dict(owner_sha=sc.owner_sha,root_sha=sc.root_sha,tick=sc.tick,action_sha=sc.action_sha);after,cust=append_typed(q,m,l,typed,pn,sn,cn,proof,actual,scope);alt.update(status='actual_typed_current_qualified',after=asdict(after),custody=cust,actual_scope=scope,actual_raw_parity=True);save()
    else:alt['status']='typed_current_refused_no_positive_actual_commit';save()
   finally:
    core.load_runtime_state(baseline,remove_missing_attributes=True,_transactional=False);alt['current_rollback_exact']=eq(scope_state(core,q,m),cur);save();need(alt['current_rollback_exact'],'same-run complete current owner rollback after distinct typed arm')
   need(learned(core)==wt and q.validate(m).payload==h0,'full immutable weight/source h');d.update(status='fixed_current_panel_completed',physical_authority=False,complete_route_latency_authority=False,same_delivered_dose_authority=False);save()
  d['prepared_rest_rollback_exact']=eq(scope_state(core,q,m),rest);save();need(d['prepared_rest_rollback_exact'],'ordinary complete prepared rest rollback')
 except BaseException as ex:d.update(status='engineering_failure_or_fixed_reproduction_refusal',error=type(ex).__name__+': '+str(ex));save();raise
 finally:
  if core is not None:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--cal',type=Path,required=True);p.add_argument('--lock',type=Path,required=True);p.add_argument('--event-lock',type=Path,required=True);p.add_argument('--archive',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);p.add_argument('--mapping-archive',type=Path,required=True);p.add_argument('--panel-lock',type=Path,required=True);a=p.parse_args();a.directory.mkdir(parents=True,exist_ok=True);run(a.assets,a.directory,a.cal,a.lock,a.event_lock,a.archive,a.audit,a.mapping_archive,a.panel_lock)
