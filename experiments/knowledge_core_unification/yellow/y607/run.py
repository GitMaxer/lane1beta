"""One fixed repeated native no-reference rescue at archived first tick30.
Only that initial rescue; subsequent continuation screened stock, no other
geometry interventions or retune. Complete route compared only if both complete.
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
from experiments.knowledge_core_unification.yellow.y448.run import learned
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpair
from experiments.knowledge_core_unification.yellow.y508.capture import warm,freeze
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,propose
from experiments.knowledge_core_unification.yellow.y558.run import chemistry,safety,PROMPT
from experiments.knowledge_core_unification.yellow.y558.audit import eq
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,validate
from experiments.knowledge_core_unification.yellow.y563.run import advance as old_advance
from experiments.knowledge_core_unification.yellow.y564.frontier import detached_plan as initial_plan,solve_current as initial_region
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y561.staged import Scope
from experiments.knowledge_core_unification.yellow.y590.frontier import need,body
from experiments.knowledge_core_unification.yellow.y593.native import execute_current
from experiments.knowledge_core_unification.yellow.y593.run import scope_state
from experiments.knowledge_core_unification.yellow.y593.compare import physical_projection
from experiments.knowledge_core_unification.yellow.y596.run import prior_exact,rollback_preview
from experiments.knowledge_core_unification.yellow.y600.run import run_arm,PHASES
from experiments.knowledge_core_unification.yellow.y600.custody import suffix,advance
from experiments.knowledge_core_unification.yellow.y600.observe import stock_proof
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from .lock import lock as make_lock,SEED,TICK
from .rescue import build_rescue,structural_choices,select_rescue

def same_external_scope(a,b):
 return eq({k:v for k,v in a.items() if k!='owner_sha'},{k:v for k,v in b.items() if k!='owner_sha'})

def same_archive_raw(a,b):
 need(eq(physical_projection(a),physical_projection(b)),'actual archived raw physical tensors, native frame, branch, resource, action differ')
 return True

def reproduce_reference(arm,arc):
 need(arm['status']==arc['status']=='qualified_complete_field' and same_external_scope(arm['start_scope'],arc['start_scope']) and len(arm['records'])==len(arc['records']) and eq(arm['counts'],arc['counts']) and eq(arm['final_ledger']['seen'],arc['final_ledger']['seen']) and eq(arm['final_ledger']['measured'],arc['final_ledger']['measured']) and eq(arm['final_ledger']['spent'],arc['final_ledger']['spent']),'exact archived full screened stock reference route, factual field and actual counts')
 for r,a in zip(arm['records'],arc['records'],strict=True):
  need(r['tick']==a['tick'] and same_external_scope(r['current'],a['current']) and eq(r['safe'],a['safe']) and eq(r['route'],a['route']) and r['plan_sha']==a['plan_sha'] and same_archive_raw(r['shadow']['raw'],a['shadow']['raw']) and same_archive_raw(r['actual'],a['actual']) and len(r['reference'])==len(a['reference']),'exact archived same-current native root and selected stock raw receipt')
  for x,y in zip(r['reference'],a['reference'],strict=True):need(x['spec']['action_sha']==y['spec']['action_sha'] and x['spec']['signature_sha']==y['spec']['signature_sha'] and x['proof']['qualified']==y['proof']['qualified'] and same_archive_raw(x['stock']['raw'],y['stock']['raw']),'actual archived current original stock branch probe')
 return dict(all_native_current_roots_exact=True,all_selected_physical_receipts_exact=True,all_reference_probe_physical_receipts_exact=True,full_measured_field_exact=True,cross_process_full_owner_start_exact=arm['start_scope']['owner_sha']==arc['start_scope']['owner_sha'],actual_original_zero_drive=bool(arm['records'][0]['selected_id'] is None and not any(arm['records'][0]['actual']['receipt']['qualified']) and F(*arm['records'][0]['custody']['actual_spent'])==0))

def compare(base,rescue):
 cont=rescue.get('continuation');need(base['status']=='qualified_complete_field','actual baseline full route required');out=dict(status='current_rescue_refused_no_full_causal_pair' if cont is None else 'both_complete' if cont['status']=='qualified_complete_field' else 'rescue_continuation_refused',actual_reference_current_new_coords=0,actual_rescue_current_new_coords=rescue.get('custody',{}).get('actual_added_count',0),actual_reference_current_branch_units=0,actual_rescue_current_branch=rescue.get('custody',{}).get('actual_spent'),actual_rescue_current_tonic_units=0 if rescue.get('custody') else None,reference_continuation_committed=base['counts']['committed'],rescue_continuation_committed=(rescue['counts']['committed']+cont['counts']['committed']) if cont is not None else rescue['counts']['committed'],reference_speculative=sum(base['counts'][k] for k in PHASES[:-1]),rescue_speculative=sum(rescue['counts'][k] for k in PHASES[:-1])+(sum(cont['counts'][k] for k in PHASES[:-1]) if cont is not None else 0),physical_authority=False,energy_authority=False,pure_geometry_authority=False,independent_owner_count=0)
 if cont is not None and cont['status']=='qualified_complete_field':
  a,b=F(*base['final_ledger']['spent']),F(*cont['final_ledger']['spent']);out.update(reference_complete=True,rescue_complete=True,actual_reference_total_branch=list(base['final_ledger']['spent']),actual_rescue_total_branch=list(cont['final_ledger']['spent']),actual_total_branch_saving_units=int((a-b)*2**22),actual_total_branch_saving_percent=float((a-b)/a*100),actual_committed_tick_saving=out['reference_continuation_committed']-out['rescue_continuation_committed'],reference_max_error=base['max_error'],rescue_max_error=cont['max_error'])
 return out

def run(assets,directory,raw_path,archive_path,lock_path):
 out=directory/f'{SEED}.json';need(not out.exists(),'one fixed repeated owner only, no retry or substitute');d=dict(seed=SEED,status='running',scope='actual first no-reference nominal location obligation stock rescue, fixed repeated owner28581 tick30, no later rescues',physical_ticks=0,preview_ticks=0,training_ticks=0,warmup_ticks=0,prefix_counts=dict(committed=0,preview=0),arms={});core=None
 def save():
  aa=list(d['arms'].values());rr=d['arms'].get('rescue',{}).get('continuation');aa+=([rr] if rr else []);d['physical_ticks']=d['training_ticks']+d['warmup_ticks']+d['prefix_counts']['committed']+sum(x['counts']['committed'] for x in aa);d['preview_ticks']=d['prefix_counts']['preview']+sum(sum(x['counts'][k] for k in PHASES[:-1]) for x in aa);tmp=out.with_suffix('.partial');tmp.write_text(json.dumps(d,separators=(',',':'),allow_nan=False));tmp.replace(out)
 def checkpoint(raw):
  with (directory/f'{SEED}.journal.jsonl').open('a') as f:f.write(json.dumps(raw,separators=(',',':'),allow_nan=False)+'\n')
  save()
 save()
 try:
  lock=json.loads(lock_path.read_text());body(lock);need(eq(make_lock(raw_path,archive_path),lock),'exact predeclared archive-only earliest rescue opportunity');d['lock_sha']=lock['sha'];doc=json.loads(raw_path.read_text());arc=doc['arms']['stock_reference'];ar0=arc['records'][0]
  torch.set_num_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
  for n,pin in ASSETS.items():need(sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin,'actual GPT2 assets')
  core=Flat(assets,workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,128),speech_representation='coincidence',collect_telemetry=False);need(core.moe_cortex.n_columns==4 and core.moe_cortex.top_k_active==2,'actual native topology')
  t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')]
  try:core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'))
  finally:d['training_ticks']=clocks(core)[0]-t[0];save()
  need(d['training_ticks']==20,'fixed original neutral training');freeze(core);t=clocks(core)
  try:d['warmup']=warm(core,PROMPT)
  finally:d['warmup_ticks']=clocks(core)[0]-t[0];save()
  need(d['warmup_ticks']==8 and eq(d['warmup'],doc['warmup']) and learned(core)==lock['frozen_weight'],'actual archived warmup frames/learned pin');trees=tuple(c.dendrite for c in core.moe_cortex.columns);caps=tuple(len(valid(t)) for t in trees);trees_raw=[dict(w_syn=packed(t.w_syn),mask=packed(t.mask),cascade=packed(t.w_branch_cascade),d=t.d,k=t.k,enable_deep_7level=bool(t.enable_deep_7level)) for t in trees];need([BranchCodec.pin(t) for t in trees]==lock['tree_pins'],'archived actual native branch tree pins')
  w=world(SEED+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=SEED);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',doc['source'],'patient'));h0=q.validate(m).payload;rest=scope_state(core,q,m);need(same_external_scope(rest,doc['prepared_scope']) and q.packet.source_pin==lock['source_pin'] and q.packet.h_sha==lock['h_sha'],'same archived prepared native root/RNG/clock/resources/weight/source h');g=choose(q.packet.h()>0,caps,safety(chemistry(core)),active_cap=2);cc0,p0=build(q,m,g,trees,budget_multiple=1.);need(eq(asdict(p0),doc['plan']) and eq(asdict(g),doc['geometry']),'same archive immutable whole original branch budget/geometry');d.update(source=q.packet.source_pin,h_sha=q.packet.h_sha,weight=rest['weight'],trees=trees_raw,prepared_scope=rest,archive_rest_full_owner_exact=rest['owner_sha']==lock['archive_rest_owner_sha']);save()
  with core.evaluation_context():
   s0=start(p0,rest['clock'][0]);l0=begin(q,m,rest['clock'][0],p0.budget,p0.scale);s0,r=old_advance(core,q,m,cc0,p0,s0,'correct',d['prefix_counts'],checkpoint,1);need(len(r['records'])==1 and r['records'][0]['receipt']['frame']['tick']==29,'fixed actual original first measured prefix');pr=prior_exact(r['records'][0],doc['prefix_steps'][0]['records'][0]);d.update(prefix_steps=[r],prefix_reproduction=pr);l=append_epoch(q,m,l0,g,p0,[r['records'][0]['receipt']]);v0,seen0=validate(q,m,l);need(eq(asdict(l),doc['prefix_ledger']) and l.seal==lock['prefix_ledger_seal'] and int(seen0.sum())==lock['prefix_coordinates'],'exact old measured four-coordinate prefix');d['prefix_ledger']=asdict(l);save()
   pending=(q.packet.h()>0)&~seen0;block=min(g.facet_zone[i] for i in np.flatnonzero(pending.any(axis=1)));need(block==doc['blocked_zone']==0 and all(safety(chemistry(core))),'reproduce exact controlled original block')
   with torch.no_grad():core.chemistry.zone_atp[block]=.20;core.chemistry.zone_ado[block]=.80
   ch=chemistry(core);safe=safety(ch);need(eq(ch,doc['controlled_chemistry']) and same_external_scope(scope_state(core,q,m),doc['controlled_scope']),'actual archived controlled root/chemistry');witness=initial_region(q,m,l,trees,safe);need(eq(witness,doc['initial_residual_witness']),'same archived actual remaining geometry witness');det=initial_plan(q,m,l,trees,safe,witness);cc,p=det['codecs'],det['plan'];c=witness['result']['selected'];mp=dict(facet_zone=c['facet_zone'],facet_offset=c['facet_offset']);s=start(p,l.next_tick-1);need(eq(asdict(p),doc['shared_plan']) and eq(mp,doc['shared_mapping']),'same exact remaining source geometry');x=core.compute_stimulus_vec64(core.encode_text(PROMPT));cur0=scope_state(core,q,m);need(same_external_scope(cur0,doc['shared_scope']) and eq(packed(x),doc['stimulus']) and cur0['root_sha']==lock['archive_current_root_sha'] and cur0['clock']==lock['archive_current_clock'] and cur0['rng']==lock['archive_current_rng'] and cur0['resource']['sha']==lock['archive_current_resource_sha'],'fixed original current native root/RNG/clock/resource/stimulus mismatch refusal');d.update(current_scope=cur0,archive_current_full_owner_exact=cur0['owner_sha']==lock['archive_current_owner_sha'],shared_plan=asdict(p),shared_mapping=mp,stimulus=packed(x));save()
   baseline=core.export_runtime_state();a=dict(label='reference',counts={k:0 for k in PHASES});d['arms']['reference']=a;save()
   try:run_arm(core,q,m,h0,l,p,s,cc,mp,trees,trees_raw,x,cur0,'stock_reference',a,save,checkpoint);d['reference_reproduction']=reproduce_reference(a,arc);need(d['reference_reproduction']['actual_original_zero_drive'],'exact genuine archived no-reference actual zero drive current');save()
   finally:core.load_runtime_state(baseline,remove_missing_attributes=True,_transactional=False);a['shared_owner_rollback_exact']=eq(scope_state(core,q,m),cur0);save();need(a['shared_owner_rollback_exact'],'exact complete shared root rollback after actual full reference')
   # One fixed current location-obligation rescue, no subsequent rescue.
   b=dict(label='rescue',counts={k:0 for k in PHASES},status='observing');d['arms']['rescue']=b;wall=time.perf_counter();save()
   try:
    sh=rollback_preview(core,q,m,p,s,cc,x,propose(p,s,safe,(),'correct'),cur0,'shadow',b['counts'],checkpoint);route=tuple(sh['raw']['receipt']['frame']['active']);need(route==tuple(lock['native_route']) and same_archive_raw(sh['raw'],ar0['shadow']['raw']),'exact actual same-root original no-drive stock shadow');b['shadow']=sh;refs=structural_choices(q,m,l,trees,p,s,cc,mp,cur0,safe,route);need(not refs,'actual current route truly no structural reference');opts,receipt,reg=build_rescue(q,m,l,trees,p,s,cc,mp,cur0,safe,route,[],[]);need(len(opts)==1 and reg['result']['sha']==lock['region_result_sha'] and receipt['nominal_anchor_only'],'same locked unique nominal unobserved location anchor');sp,pp,st,codes,mapping,bound,built=opts[0];need(sp['id']==lock['candidate_id'] and sp['signature_sha']==lock['candidate_signature_sha'] and sp['plan_sha']==lock['candidate_plan_sha'] and sp['action_sha']==lock['candidate_action_sha'] and sp['requested_facts_sha']==lock['requested_facts_sha'] and sp['current_mass_units']==lock['candidate_current_mass_units'] and sp['residual_nominal_units']==lock['candidate_full_pending_nominal_units'],'exact locked current original head facet and candidate plan/nominal dose');b.update(region=receipt,spec=sp,plan=asdict(pp),mapping=mapping,suffix=bound);save()
    sub=tuple(sp['subset']);decision=propose(pp,st,safe,sub,'correct');stock=rollback_preview(core,q,m,pp,st,codes,x,decision,cur0,'alternative_stock',b['counts'],checkpoint,probe_stock=True);proof=stock_proof(sp,stock,cur0,pp,st,codes,trees_raw,safe,route);sel=select_rescue(receipt,[proof]);b.update(stock=stock,proof=proof,selection=sel);save()
    if sel['selected_id'] is None:b['status']='actual_current_rescue_refused';save()
    else:
     need(sel['selected_id']==sp['id'] and eq(scope_state(core,q,m),cur0) and q.validate(m).payload==h0 and getattr(core,'external_sleep_phase_fn',None) is None,'same complete actual root before separate positive rescue commit');require_quiescent_prediction_credit(core.spiking_language_loop,'Y607 actual initial rescue');sc=Scope(**stock['scope']);_,actual=execute_current(core,q,m,codes,pp,st,x,decision,sc,'committed',b['counts'],checkpoint,None,True,cur0['resource']);b['actual']=actual;save();need(digest(actual)==stock['sha'] and all(actual['receipt']['qualified'][z] for z in sub) and actual['actual_tonic_units']==0,'actual separate rescue native raw parity and same zone own event/inverse');scope=dict(owner_sha=sc.owner_sha,root_sha=sc.root_sha,tick=sc.tick,action_sha=sc.action_sha);after,ns,cust=advance(q,m,l,trees,pp,st,codes,mapping,actual['receipt'],scope,cur0['owner_sha'],cur0['root_sha'],route,safe,bound);v1,seen1=validate(q,m,after);need(cust['full_requested'] and cust['actual_added_count']==lock['requested_coordinates'] and cust['actual_added_sha']==lock['requested_facts_sha'] and F(*cust['actual_spent'])*2**22==lock['candidate_current_mass_units'] and v1[seen0].tobytes()==v0[seen0].tobytes(),'actual original requested three coords, prior four bitwise, same original budget/spent');b.update(actual_scope=scope,custody=cust,after_ledger=asdict(after),after_state=asdict(ns),status='actual_current_rescue_qualified');save()
     cur1=scope_state(core,q,m);cont=dict(label='screened_stock_after_single_rescue',counts={k:0 for k in PHASES});b['continuation']=cont;save();run_arm(core,q,m,h0,after,pp,ns,codes,mapping,trees,trees_raw,x,cur1,'stock_reference',cont,save,checkpoint);b['status']='complete_rescue_attempt';save()
   finally:core.load_runtime_state(baseline,remove_missing_attributes=True,_transactional=False);b['shared_owner_rollback_exact']=eq(scope_state(core,q,m),cur0);b['wall_seconds']=time.perf_counter()-wall;save();need(b['shared_owner_rollback_exact'],'exact complete shared owner rollback after independent rescue arm')
   d['comparison']=compare(a,b);d['status']='complete_fixed_repeated_rescue_panel';save()
  d['prepared_rest_rollback_exact']=eq(scope_state(core,q,m),rest);save();need(d['prepared_rest_rollback_exact'],'exact ordinary complete prepared owner rollback')
 except BaseException as ex:d.update(status='fixed_panel_refusal_or_engineering_failure',error=type(ex).__name__+': '+str(ex));save();raise
 finally:
  if core is not None:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--archive',type=Path,required=True);p.add_argument('--lock',type=Path,required=True);a=p.parse_args();a.directory.mkdir(parents=True,exist_ok=True);run(a.assets,a.directory,a.raw,a.archive,a.lock)
