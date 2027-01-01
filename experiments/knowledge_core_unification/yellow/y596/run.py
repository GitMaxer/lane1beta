"""One fixed repeated native nonempty-prefix three-signature current panel.
Staged until root review. No other owner, replacement, tuning or runtime writes.
"""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
from fractions import Fraction as F
import numpy as np,torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed,scoped
from experiments.knowledge_core_unification.yellow.y434.calibration import clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y448.run import learned
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y508.capture import warm,freeze
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,propose
from experiments.knowledge_core_unification.yellow.y558.run import chemistry,safety,PROMPT
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,validate
from experiments.knowledge_core_unification.yellow.y563.run import advance
from experiments.knowledge_core_unification.yellow.y564.frontier import detached_plan as old_detached_plan
from experiments.knowledge_core_unification.yellow.y585.epoch import replay_residual
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y561.staged import Scope
from experiments.knowledge_core_unification.yellow.y590.frontier import solve_current,canonical_sig,need,body
from experiments.knowledge_core_unification.yellow.y590.plan import _build_verified,append_current
from experiments.knowledge_core_unification.yellow.y593.native import execute_current
from experiments.knowledge_core_unification.yellow.y593.run import scope_state,native_root
from experiments.knowledge_core_unification.yellow.y593.compare import append_no_dose,compare_qualified
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from .lock import lock as make_lock,SEED,TICK
from .screen import probe,qualify,seal_selection
PHASES=('shadow','stock_probe','active_preview','committed','next_no_drive')

def old_projection(raw,new=False):
 """Y563/Y585 stock-only observer has no actual resource/comparator metadata;
 compare exactly all archived fields, not fabricated older resource data.
 """
 branches=[];locals_=[]
 for b in raw['branch_rows']:
  branches.append(None if b is None else {k:v for k,v in b.items() if not new or k!='tree_sha'})
 for r in raw['local_rows']:
  if r is None:locals_.append(None);continue
  keys=('tick','stock_tonic','native_s','native_v_s_pre_reset','native_theta_eff')
  if new:need(eq(r['stock_tonic'],r['actual_tonic']),'original archived stock-only comparator, no tonic intervention')
  need(set(keys)<=set(r),'archived raw local fields');locals_.append({k:r[k] for k in keys})
 return dict(receipt=raw['receipt'],branch_rows=branches,local_rows=locals_,measured_branch=raw['measured_branch'])

def prior_exact(row,arch):
 keys=('pre_chemistry','safe','pre_rng','snapshot_sha','shadow','candidates','lazy','selected','receipt','branch_rows','local_rows','measured_branch')
 # archived Y563 shadow/candidate raw contains no owner-scope SHA. All fields
 # are exact except cross-process full owner SHA and derived group owner SHA.
 need(all(eq(row[k],arch[k]) for k in keys),'exact archived prior actual current/shadow/candidates/branch/raw receipt')
 need(eq({k:v for k,v in row['group_verified'].items() if k!='sha'},{k:v for k,v in arch['group_verified'].items() if k!='sha'}),'prior exact native full group physical invariants')
 return dict(physical_receipts_exact=True,archive_full_owner_exact=row['pre_sha']==arch['pre_sha'])

def old_current_exact(raw,arch):
 need(raw['actual_tonic_units']==0 and eq(old_projection(raw,True),old_projection(arch)),'exact original archived stock native tensors, branch inverse, frame and decision');return True

def same_facts(q,m,l,after,lock):
 v0,s0=validate(q,m,l);v,s=validate(q,m,after);ad={(int(i),int(j)) for i,j in zip(*np.nonzero(s&~s0))}
 need(np.all(s[s0]) and v[s0].tobytes()==v0[s0].tobytes() and digest(sorted(ad))==lock['requested_facts_sha'] and len(ad)==lock['requested_coordinates'],'exact requested original whole facts and immutable nonempty measured prefix')
 return float(np.max(abs(v[s]-q.packet.h()[s])))

def fixed_specs(q,m,l,trees,safe,route,p,s,mp,cc,ss,cur,lock):
 v=solve_current(q,m,l,trees,safe,route,p,s,mp['facet_zone'],mp['facet_offset'],cc,ss,cur['owner_sha'],cur['root_sha'],explicit=True);need(v['result']['sha']==lock['region_result_sha'] and v['result']['complete'],'same fixed archived complete current geometry region')
 specs={};ref=canonical_sig(v['reference']['reference_signature']);current_ids=[]
 for sp in lock['candidates']:
  ident=sp['id']
  if ident=='original':plan,st,codecs,built,sub=p,s,cc,None,ss;sig=ref
  else:
   built=_build_verified(q,m,l,trees,v,ident);plan,st,codecs,sub=built['plan'],start(built['plan'],l.next_tick-1),built['codecs'],built['subset'];sig=canonical_sig(built['signature'])
  need(plan.identity==sp['plan_sha'] and tuple(sub)==tuple(sp['subset']) and digest(sig)==sp['signature_sha'] and propose(plan,st,safe,sub,'correct')['sha']==sp['action_sha'],'same predeclared exact physical action signature/plan')
  pending=sum((F(*b.mass) for z,j in enumerate(st.cursor) for b in plan.batches[z][j:]),F(0));need(pending*2**22==sp['residual_nominal_units'] and pending<=F(*l.budget)-F(*l.spent),'exact entire residual represented nominal under unchanged remaining budget')
  specs[ident]=(plan,st,codecs,sub,built);current_ids.append(ident)
 need(len(specs)==3,'all fixed physical signatures, no replacement');return specs,v

def rollback_preview(core,q,m,plan,st,codecs,x,d,current,phase,counter,checkpoint,prepared=None,probe_stock=False):
 life=core.life;snap=life.export_tick_snapshot(core);need(data_sha256(snap)==current['root_sha'] and eq(scope_state(core,q,m),current),'same complete current owner before actual candidate preview');scope=Scope(current['owner_sha'],current['root_sha'],d['sha'],d['tick'],4,'observed_current');require_quiescent_prediction_credit(core.spiking_language_loop,'Y596 actual same-current candidate preview')
 try:_,raw=execute_current(core,q,m,codecs,plan,st,x,d,scope,phase,counter,checkpoint,prepared,probe_stock,current['resource'])
 finally:life.restore_tick_snapshot(core,snap)
 restored=dict(root_sha=native_root(core),rng=rng_pin(),clock=list(clocks(core)),resource_sha=scope_state(core,q,m)['resource']['sha'],same_life=core.life is life);need(restored==dict(root_sha=current['root_sha'],rng=current['rng'],clock=current['clock'],resource_sha=current['resource']['sha'],same_life=True) and eq(scope_state(core,q,m),current),'exact preview native root including full same-run owner/RNG/clock/resources rollback')
 o=dict(scope=asdict(scope),raw=raw,sha=digest(raw),restored=restored,physical_authority=False);checkpoint(dict(phase=phase,receipt=o));return o

def run(assets,directory,archive_path,region_path,lock_path):
 out=directory/f'{SEED}.json';need(not out.exists(),'one fixed panel only');d=dict(seed=SEED,status='running',scope='actual same-request three-signature nonempty prefix fixed repeated archive, no new independent organism',physical_ticks=0,preview_ticks=0,training_ticks=0,warmup_ticks=0,prior_counts=dict(committed=0,preview=0),counts={k:0 for k in PHASES},arms={});core=None
 def save():
  d['physical_ticks']=d['training_ticks']+d['warmup_ticks']+d['prior_counts']['committed']+d['counts']['committed']+d['counts']['next_no_drive'];d['preview_ticks']=d['prior_counts']['preview']+sum(d['counts'][z] for z in PHASES[:3]);tmp=out.with_suffix('.partial');tmp.write_text(json.dumps(d,separators=(',',':'),allow_nan=False));tmp.replace(out)
 def checkpoint(raw):
  with (directory/f'{SEED}.journal.jsonl').open('a') as f:f.write(json.dumps(raw,separators=(',',':'),allow_nan=False)+'\n')
  save()
 save()
 try:
  lock=json.loads(lock_path.read_text());body(lock);need(eq(make_lock(archive_path,region_path),lock),'exact predeclared fixed archived multipath lock');d['lock_sha']=lock['sha'];doc=json.loads(archive_path.read_text());a=doc['arms']['frontier_remap'];arow=next(r for r in a['continuation']['records'] if r['receipt']['frame']['tick']==TICK);origin=next(z for z in arow['candidates'] if z['subset']==arow['selected'])
  torch.set_num_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
  for n,pin in ASSETS.items():need(sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin,'actual native GPT2 assets')
  core=Flat(assets,workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,128),speech_representation='coincidence',collect_telemetry=False);need(core.moe_cortex.n_columns==4 and core.moe_cortex.top_k_active==2,'actual original topology')
  t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')]
  try:core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'))
  finally:d['training_ticks']=clocks(core)[0]-t[0];save()
  need(d['training_ticks']==20,'actual original neutral training');freeze(core);t=clocks(core)
  try:d['warmup']=warm(core,PROMPT)
  finally:d['warmup_ticks']=clocks(core)[0]-t[0];save()
  need(d['warmup_ticks']==8 and eq(d['warmup'],doc['warmup']) and learned(core)==lock['frozen_weight'],'actual archived warmup frames and learned weight pin')
  trees=tuple(c.dendrite for c in core.moe_cortex.columns);caps=tuple(len(valid(t)) for t in trees);need([BranchCodec.pin(t) for t in trees]==lock['tree_pins'],'archived actual native branch gains/tree pins')
  w=world(SEED+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=SEED);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',doc['source'],'patient'));h0=q.validate(m).payload;need(q.packet.h_sha==lock['h_sha'] and q.packet.source_pin==lock['source_pin'],'archived actual source/h')
  g=choose(q.packet.h()>0,caps,safety(chemistry(core)),active_cap=2);cc0,p0=build(q,m,g,trees,budget_multiple=1.);need(eq(asdict(p0),doc['plan']) and eq(asdict(g),doc['geometry']),'archived original whole source geometry and immutable budget')
  rest=scope_state(core,q,m);need(rest['clock']==lock['archive_rest_clock'] and rest['rng']==lock['archive_rest_rng'] and eq(chemistry(core),doc['initial_chemistry']),'archived actual prepared clock/RNG/chemistry');d['prepared_scope']=rest;d['archive_rest_full_owner_exact']=rest['owner_sha']==lock['archive_rest_owner_sha'];save()
  with core.evaluation_context():
   s0=start(p0,rest['clock'][0]);l0=begin(q,m,rest['clock'][0],p0.budget,p0.scale)
   s0,prior=advance(core,q,m,cc0,p0,s0,'correct',d['prior_counts'],checkpoint,1);need(len(prior['records'])==1 and lock['prefix_tick_ids']==[29],'exact first actual measured prefix tick');r0=prior['records'][0];d['prior_prefix']=r0;d['prior_prefix_reproduction']=prior_exact(r0,a['prefix']['steps'][0]['records'][0]);prefix=[r0['receipt']];l1=append_epoch(q,m,l0,g,p0,prefix);need(eq(asdict(l1),a['prefix']['ledger']),'exact archived measured initial prefix ledger');save()
   pending=(q.packet.h()>0)&~validate(q,m,l1)[1];block=min(g.facet_zone[i] for i in np.flatnonzero(pending.any(axis=1)));need(block==lock['archive_controller_root']['blocked']==0 and all(safety(chemistry(core))),'reproduce original controlled physiological perturbation only')
   with torch.no_grad():core.chemistry.zone_atp[block]=.20;core.chemistry.zone_ado[block]=.80
   ch=chemistry(core);safe0=safety(ch);need(eq(ch,lock['archive_controller_root']['chemistry']) and list(clocks(core))==lock['archive_controller_root']['clock'] and rng_pin()==lock['archive_controller_root']['rng'] and learned(core)==lock['frozen_weight'],'archived actual controlled root physiology')
   oldw=a['witness'];det=old_detached_plan(q,m,l1,trees,safe0,oldw);p,cc=det['plan'],det['codecs'];mp=oldw['result']['selected'];need(eq(asdict(p),a['plan']) and eq(mp['facet_zone'],a['mapping']['facet_zone']) and eq(mp['facet_offset'],a['mapping']['facet_offset']),'same archived residual geometry')
   s=start(p,l1.next_tick-1);stim=[];orig=core.compute_stimulus_vec64
   def capture(ids):
    z=orig(ids);stim.append(z.detach().clone());return z
   # Capture the actual existing advance's sensory vector, without a second
   # compute_stimulus call that could mutate temporal caches/RNG at target.
   with scoped(core,'compute_stimulus_vec64',capture):s,pre=advance(core,q,m,cc,p,s,'correct',d['prior_counts'],checkpoint,1)
   need(len(stim)==len(pre['records'])==1 and lock['residual_pre_tick_ids']==[30],'exact prior residual no-drive and actual original stimulus');x=stim[0];r1=pre['records'][0];need(r1['selected'] is None,'archived actual residual no-drive');d['prior_residual']=r1;d['prior_residual_reproduction']=prior_exact(r1,a['continuation']['records'][0]);rows=[r1['receipt']];l=replay_residual(q,m,l0.start_tick,l0.budget,l0.scale,[(g,p0,prefix)],trees,safe0,oldw,rows);need(l.seal==lock['prefix_ledger_seal'] and l.measured['sha']==lock['prefix_measurement_sha'] and l.seen['sha']==lock['prefix_seen_sha'] and list(l.spent)==lock['prefix_spent'],'same actual archived measured nonempty prefix and global dose/absolute clock');save()
   cur=scope_state(core,q,m);safe=safety(chemistry(core));route=tuple(lock['current_route']);ss=tuple(arow['selected']);need(cur['root_sha']==lock['archive_current_root_sha'] and cur['clock']==[TICK-1,TICK-1] and cur['rng']==lock['archive_current_rng'] and eq(chemistry(core),lock['archive_pre_chemistry']) and cur['weight']==lock['frozen_weight'] and list(safe)==lock['safe'],'actual archived target public root/RNG/clock/current chemistry/learned mismatch refusal')
   require_quiescent_prediction_credit(core.spiking_language_loop,'Y596 fixed current group');need(getattr(core,'external_sleep_phase_fn',None) is None,'no external callback');d.update(current_scope=cur,archive_current_full_owner_exact=cur['owner_sha']==lock['archive_current_owner_sha'],resource_scope='new same-run measured resources, not older archive',stimulus=packed(x),prefix_ledger=asdict(l));specs,witness=fixed_specs(q,m,l,trees,safe,route,p,s,mp,cc,ss,cur,lock);d['current_region_sha']=witness['result']['sha'];save()
   baseline=core.export_runtime_state();sh=rollback_preview(core,q,m,p,s,cc,x,propose(p,s,safe,(),'correct'),cur,'shadow',d['counts'],checkpoint);need(old_current_exact(sh['raw'],arow['shadow']['raw']) and tuple(sh['raw']['receipt']['frame']['active'])==route,'exact original archived current stock shadow and active top2');d['shadow']=sh;save()
   # One stock probe per distinct physical signature; zero/current minimum
   # staged active only where exact branch inverse and all local bounds pass.
   for spec in lock['candidates']:
    ident=spec['id'];plan,st,codecs,sub,built=specs[ident];arm=dict(id=ident,status='preview_pending',owner_sha=cur['owner_sha'],root_sha=cur['root_sha'],current_tick=TICK,stimulus_sha=packed(x)['sha']);d['arms'][ident]=arm;decision=propose(plan,st,safe,sub,'correct');stock=rollback_preview(core,q,m,plan,st,codecs,x,decision,cur,'stock_probe',d['counts'],checkpoint,probe_stock=True);arm['stock_probe']=stock;save()
    if ident=='original':arm['archive_stock_exact']=old_current_exact(stock['raw'],origin['raw']);save()
    screen=probe(plan,st,codecs,doc['trees'],spec,stock,cur,safe,route);arm['screen']=screen;save();active=None
    if screen['admitted_to_exact_active_preview'] and screen['local_cost_units']>0:active=rollback_preview(core,q,m,plan,st,codecs,x,decision,cur,'active_preview',d['counts'],checkpoint,screen['prepared']);arm['active_preview']=active;save()
    candidate,proof=qualify(plan,st,codecs,doc['trees'],spec,stock,screen,active,cur,safe,route);arm.update(candidate=candidate,proof=proof,status='preview_qualified' if proof['status']=='qualified' else 'current_candidate_refused_no_commit');save()
   # All three previews sealed before any positive current actual commitment.
   sel=seal_selection(lock,cur,list(d['arms'].values()));d['selection']=sel;save()
   original_ok=d['arms']['original']['status']=='preview_qualified'
   for ident in (sel['qualified_ids'] if original_ok else []):
    arm=d['arms'][ident];plan,st,codecs,sub,built=specs[ident];cand=arm['candidate'];decision=propose(plan,st,safe,sub,'correct');pp=cand['prepared'] if cand['execution_kind']=='joint' else None;pr=cand['execution_kind']=='stock';scope=Scope(**cand['stock_probe']['scope']);need(eq(scope_state(core,q,m),cur) and q.validate(m).payload==h0 and getattr(core,'external_sleep_phase_fn',None) is None,'complete current same-run owner before independent actual commitment');require_quiescent_prediction_credit(core.spiking_language_loop,'Y596 independent actual selected commitment')
    try:
     ns,actual=execute_current(core,q,m,codecs,plan,st,x,decision,scope,'committed',d['counts'],checkpoint,pp,pr,cur['resource']);need(digest(actual)==cand['sha'] and all(actual['receipt']['qualified'][z] for z in sub),'actual separate native commit matches candidate preview exact raw');arm['committed']=actual;save()
     if ident=='original':after=replay_residual(q,m,l0.start_tick,l0.budget,l0.scale,[(g,p0,prefix)],trees,safe0,oldw,rows+[actual['receipt']])
     else:after=append_current(q,m,l,built,actual['receipt'],dict(owner_sha=scope.owner_sha,root_sha=scope.root_sha,tick=scope.tick,action_sha=scope.action_sha))
     er=same_facts(q,m,l,after,lock);mass=F(*after.spent)-F(*l.spent);pending=sum((F(*b.mass) for z,j in enumerate(ns.cursor) for b in plan.batches[z][j:]),F(0));remaining=F(*after.budget)-F(*after.spent);need(mass*2**22==next(z['current_mass_units'] for z in lock['candidates'] if z['id']==ident) and pending<=remaining,'actual branch dose and immutable global remaining residual obligation')
     arm.update(requested_facts_sha=lock['requested_facts_sha'],actual_ledger=dict(budget=list(after.budget),current_mass=[mass.numerator,mass.denominator],current_spent=list(after.spent),remaining_budget=[remaining.numerator,remaining.denominator],remaining_nominal_pending=[pending.numerator,pending.denominator],measured_error=er,current_ledger_seal=after.seal));save()
     cur2=scope_state(core,q,m);d2=propose(plan,ns,safety(chemistry(core)),(),'correct');scope2=Scope(cur2['owner_sha'],cur2['root_sha'],d2['sha'],d2['tick'],4,'observed_current');need(d2['tick']==TICK+1 and getattr(core,'external_sleep_phase_fn',None) is None,'next identical native sensory no-drive current');require_quiescent_prediction_credit(core.spiking_language_loop,'Y596 actual next no-drive tick');_,nx=execute_current(core,q,m,codecs,plan,ns,x,d2,scope2,'next_no_drive',d['counts'],checkpoint,None,False,cur2['resource']);need(nx['actual_tonic_units']==0 and all(v is None or F(*v['mass'])==0 for v in nx['receipt']['deliveries']) and not any(nx['receipt']['qualified']),'exact no-drive next physical dose and factual support')
     after2=append_no_dose(q,m,after,plan,ns,nx['receipt']);arm.update(next=nx,next_scope=cur2,next_tick=TICK+1,status='qualified_current_and_next_no_drive');arm['actual_ledger'].update(after_no_drive_spent=list(after2.spent),after_no_drive_ledger_seal=after2.seal,after_no_drive_next_tick=after2.next_tick);need(q.validate(m).payload==h0 and learned(core)==cur['weight'],'frozen source h and learned weights');save()
    finally:core.load_runtime_state(baseline,remove_missing_attributes=True,_transactional=False);arm['current_rollback_exact']=eq(scope_state(core,q,m),cur);save();need(arm['current_rollback_exact'],'exact complete same-run actual arm rollback')
   d['comparisons']={ident:compare_qualified(d['arms']['original'],d['arms'][ident],dict(lock,original_global_budget=lock['global_budget'])) for ident in sel['qualified_ids'] if ident!='original'} if original_ok else {};d['status']='fixed_original_current_refusal' if not original_ok else 'complete_actual_fixed_three_signature_panel' if d['comparisons'] else 'all_alternates_refuse_no_causal_pair';save()
  d['prepared_rest_rollback_exact']=eq(scope_state(core,q,m),rest);save();need(d['prepared_rest_rollback_exact'],'exact complete prepared owner rollback')
 except BaseException as ex:d.update(status='fixed_panel_refusal_or_engineering_failure',error=type(ex).__name__+': '+str(ex));save();raise
 finally:
  if core is not None:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--archive',type=Path,required=True);p.add_argument('--region',type=Path,required=True);p.add_argument('--lock',type=Path,required=True);a=p.parse_args();a.directory.mkdir(parents=True,exist_ok=True);run(a.assets,a.directory,a.archive,a.region,a.lock)
