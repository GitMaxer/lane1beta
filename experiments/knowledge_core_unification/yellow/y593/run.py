"""Fixed repeated earliest Y590 paired native pilot, staged until review.
One same-root original and one deterministic alternate, no retune."""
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
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y448.run import frame,learned
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpair
from experiments.knowledge_core_unification.yellow.y508.capture import warm,freeze
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,propose
from experiments.knowledge_core_unification.yellow.y558.run import chemistry,safety,PROMPT
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,validate
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y561.staged import Scope,LocalLimits,SharedLimits,prepare
from experiments.knowledge_core_unification.yellow.y584.resources import state as resource_state
from experiments.knowledge_core_unification.yellow.y584.arbitration import proof_candidate
from experiments.knowledge_core_unification.yellow.y590.frontier import solve_current,sig_coords,canonical_sig,need,body
from experiments.knowledge_core_unification.yellow.y590.plan import _build_verified,append_current
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from .lock import build_lock,select_candidate,SEED,TICK
from .native import execute_current
from .compare import archive_original_exact,shadow_exact,append_no_dose,compare_qualified
N=4
LL=tuple(LocalLimits() for _ in range(N))
PHASES=('shadow','stock_probe','active_preview','committed','next_no_drive')
def native_root(core):
 s=core.life.export_tick_snapshot(core);need(s['runtime_version']==2 and set(s['roots'])=={'life','chemistry','son_column','moe_cortex'},'actual native root snapshot contract');return data_sha256(s)
def scope_state(core,q,m):
 return dict(owner_sha=state_hash(core),root_sha=native_root(core),rng=rng_pin(),clock=list(clocks(core)),resource=resource_state(core),weight=learned(core),h_sha=q.validate(m).h_sha,source_pin=q.validate(m).source_pin)
def proof_typed(q,m,l0,p,g,ns,built,actual,next_raw=None):
 r=actual['receipt'];ss=tuple(r['decision']['subset']);scope=actual['resource']['scope']
 if built is None:l1=append_epoch(q,m,l0,g,p,[r])
 else:l1=append_current(q,m,l0,built,r,dict(owner_sha=scope['owner_sha'],root_sha=scope['root_sha'],tick=scope['tick'],action_sha=scope['action_sha']))
 v0,seen0=validate(q,m,l0);v1,seen1=validate(q,m,l1);added={(int(i),int(j)) for i,j in zip(*np.nonzero(seen1&~seen0))};need(added and v1[seen0].tobytes()==v0[seen0].tobytes(),'actual new same-fact custody and old prefix exact')
 return l1,added,float(np.max(abs(v1[seen1]-q.packet.h()[seen1])))
def run_arm(core,q,m,h0,l0,g,p,s,cc,ss,built,label,pre_expected,archive_row,lock,counter,arm,save,checkpoint):
 # Inside ordinary evaluation context, same actual current prepared owner.
 x=core.compute_stimulus_vec64(core.encode_text(PROMPT));life=core.life;cur=scope_state(core,q,m);need(eq(cur,pre_expected),'same complete current owner across actual pair')
 arm.update(owner_sha=cur['owner_sha'],root_sha=cur['root_sha'],current_tick=s.next_tick,stimulus_sha=packed(x)['sha'],actual_pre=cur);save()
 baseline=core.export_runtime_state();snap=life.export_tick_snapshot(core);root=data_sha256(snap);need(root==cur['root_sha'],'actual current snapshot pin')
 safe=safety(chemistry(core));need(list(safe)==lock['safe'] and s.next_tick==TICK and getattr(core,'external_sleep_phase_fn',None) is None,'actual fixed current safety/clock');require_quiescent_prediction_credit(core.spiking_language_loop,'Y593 current paired group')
 def preview(d,phase,prepared=None,probe=False):
  sc=Scope(cur['owner_sha'],root,d['sha'],d['tick'],N,'observed_current')
  try:_,raw=execute_current(core,q,m,cc,p,s,x,d,sc,phase,counter,checkpoint,prepared,probe,cur['resource'])
  finally:life.restore_tick_snapshot(core,snap)
  restored=dict(root_sha=native_root(core),rng=rng_pin(),clock=list(clocks(core)),resource_sha=resource_state(core)['sha'],same_life=core.life is life)
  need(restored==dict(root_sha=root,rng=cur['rng'],clock=cur['clock'],resource_sha=cur['resource']['sha'],same_life=True),'exact same-current native root rollback')
  o=dict(scope=asdict(sc),raw=raw,sha=digest(raw),restored=restored,physical_authority=False);checkpoint(dict(phase=phase,receipt=o));return o
 try:
  sh=preview(propose(p,s,safe,(),'correct'),'shadow');arm['shadow']=sh;save()
  need(shadow_exact(sh['raw'],archive_row['shadow']['raw']),'fixed archived native stock shadow')
  active=tuple(sh['raw']['receipt']['frame']['active']);need(list(active)==lock['native_route'] and set(ss)<=set(active),'actual original active top2')
  if label=='original':arm['archive_shadow_reproduction']=archive_original_exact(sh['raw'],archive_row['shadow']['raw'],cur['owner_sha']==lock['archive_current_owner_sha'])
  d=propose(p,s,safe,ss,'correct');stock=preview(d,'stock_probe',probe=True);arm['stock_probe']=stock;save()
  need(tuple(stock['raw']['receipt']['frame']['active'])==active,'actual same action native current route')
  archived_candidate=next(c for c in archive_row['candidates'] if list(c['subset'])==lock['original_subset'])
  if label=='original':arm['archive_stock_probe_reproduction']=archive_original_exact(stock['raw'],archived_candidate['stock_probe']['raw'],cur['owner_sha']==lock['archive_current_owner_sha'])
  scope=Scope(**stock['scope']);prepared=prepare(scope,stock['raw']['stock_rows'],ss,LL,SharedLimits(768,6144,0,'local'));arm['prepared']=prepared;save()
  c=dict(subset=ss,status='refused',stock_probe=stock,prepared=prepared,active_preview=None,execution_kind=None,raw=stock['raw'],sha=stock['sha'],cost_branch=(0,1),cost_tonic=0,physical_authority=False)
  if prepared['status']=='prepared_full_conditional':
   if prepared['joint']['selected_units']==0:candidate=stock;c['execution_kind']='stock'
   else:
    candidate=preview(d,'active_preview',prepared=prepared);c['active_preview']=candidate;c['execution_kind']='joint';arm['active_preview']=candidate;save()
    need(tuple(candidate['raw']['receipt']['frame']['active'])==active,'actual staged current route')
   raw=candidate['raw'];rec=raw['receipt'];local_ok=raw['joint_local_group']['verified'] if c['execution_kind']=='joint' else True;ok=bool(local_ok and all(rec['qualified'][z] for z in ss) and raw['actual_tonic_units']==prepared['joint']['selected_units'])
   mass=sum((F(*v['mass']) for v in rec['deliveries'] if v is not None),F(0));c.update(status='qualified' if ok else 'refused',raw=raw,sha=candidate['sha'],cost_branch=(mass.numerator,mass.denominator),cost_tonic=raw['actual_tonic_units'])
  nominal=sum((F(*p.batches[z][s.cursor[z]].mass) for z in ss),F(0));spec=dict(subset=ss,mass=(nominal.numerator,nominal.denominator));proof=proof_candidate(p,s,spec,c,cur['resource'],active,cur['owner_sha'],root,safe,'correct');arm['candidate']=c;arm['proof']=proof;save()
  if c['status']!='qualified':
   arm['status']='current_candidate_refused_no_positive_commit';save();return
  if label=='original':
   arm['archive_selected_reproduction']=archive_original_exact(c['raw'],archived_candidate['raw'],cur['owner_sha']==lock['archive_current_owner_sha'])
   need(c['raw']['actual_tonic_units']==lock['original_actual_tonic_units'],'fixed actual original represented tonic')
  # Both independent arms full same-owner boundary before actual commit.
  need(eq(scope_state(core,q,m),cur) and q.validate(m).payload==h0 and getattr(core,'external_sleep_phase_fn',None) is None,'complete owner/h/current native root before commit');require_quiescent_prediction_credit(core.spiking_language_loop,'Y593 separately committed current action')
  pp=c['prepared'] if c['execution_kind']=='joint' else None;pr=c['execution_kind']=='stock';ns,actual=execute_current(core,q,m,cc,p,s,x,d,scope,'committed',counter,checkpoint,pp,pr,cur['resource'])
  need(digest(actual)==c['sha'] and all(actual['receipt']['qualified'][z] for z in ss),'actual selected separately committed raw parity and same fact qualification');arm['committed']=actual;save()
  l1,added,er=proof_typed(q,m,l0,p,g,ns,built,actual);need(digest(sorted(added))==lock['requested_facts_sha'] and len(added)==lock['requested_coordinates'],'exact same original requested positive coordinates')
  used=unpair(l1.spent)-unpair(l0.spent);need(used*2**22==lock['original_nominal_current_units' if label=='original' else 'alternate_nominal_current_units'],'actual represented exact current branch dose')
  pending=sum((F(*b.mass) for z,j in enumerate(ns.cursor) for b in p.batches[z][j:]),F(0));remaining=unpair(l1.budget)-unpair(l1.spent);need(pending<=remaining,'actual exact remaining full-route budget, no reset')
  arm['requested_facts_sha']=digest(sorted(added));arm['actual_ledger']=dict(budget=list(l1.budget),current_mass=list((used.numerator,used.denominator)),current_spent=list(l1.spent),remaining_budget=list((remaining.numerator,remaining.denominator)),remaining_nominal_pending=list((pending.numerator,pending.denominator)),measured_error=er,current_ledger_seal=l1.seal);save()
  # One identical native neutral next tick, no branch/tonic intervention.
  cur2=scope_state(core,q,m);safe2=safety(chemistry(core));d2=propose(p,ns,safe2,(),'correct');scope2=Scope(cur2['owner_sha'],cur2['root_sha'],d2['sha'],d2['tick'],N,'observed_current')
  need(d2['tick']==TICK+1 and getattr(core,'external_sleep_phase_fn',None) is None,'fixed next identical neutral tick');require_quiescent_prediction_credit(core.spiking_language_loop,'Y593 actual next neutral tick')
  ns2,nxt=execute_current(core,q,m,cc,p,ns,x,d2,scope2,'next_no_drive',counter,checkpoint,None,False,cur2['resource'])
  need(nxt['actual_tonic_units']==0 and all(v is None or F(*v['mass'])==0 for v in nxt['receipt']['deliveries']) and not any(nxt['receipt']['qualified']),'actual next no-drive tick adds no factual drive/dose')
  l2=append_no_dose(q,m,l1,p,ns,nxt['receipt']);arm['next']=nxt;arm['next_scope']=cur2;arm['next_tick']=d2['tick'];arm['actual_ledger'].update(after_no_drive_spent=list(l2.spent),after_no_drive_ledger_seal=l2.seal,after_no_drive_next_tick=l2.next_tick)
  need(q.validate(m).payload==h0 and learned(core)==cur['weight'],'frozen source h and learned weights')
  arm['status']='qualified_current_and_next_no_drive';save()
 finally:
  core.load_runtime_state(baseline,remove_missing_attributes=True,_transactional=False)
  restored=scope_state(core,q,m);arm['current_rollback_exact']=eq(restored,cur);save();need(arm['current_rollback_exact'],'exact complete same-run owner/RNG/root/clock/resource rollback')
def run(assets,directory,archive_path,region_path,lock_path):
 out=directory/f'{SEED}.json';need(not out.exists(),'one fixed repeated panel, no retry or substitute')
 d=dict(seed=SEED,status='running',scope='actual fixed earliest same-fact changed current geometry+unequal dose, next native no-drive tick',physical_ticks=0,preview_ticks=0,training_ticks=0,warmup_ticks=0,extra_prep_ticks=0,arms={});core=None
 def save():
  t=out.with_suffix('.partial');t.write_text(json.dumps(d,separators=(',',':'),allow_nan=False));t.replace(out)
 save()
 try:
  lock=json.loads(lock_path.read_text());body(lock);need(eq(build_lock(archive_path,region_path),lock),'exact predeclared archive-only earliest geometry lock');d['lock_sha']=lock['sha'];doc=json.loads(archive_path.read_text());row=doc['source']['arms']['baseline_lex']['records'][0]
  torch.set_num_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
  for n,pin in ASSETS.items():need(sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin,'actual exact native GPT2 assets')
  core=Flat(assets,workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,128),speech_representation='coincidence',collect_telemetry=False)
  need(core.moe_cortex.n_columns==4 and core.moe_cortex.neurons_per_column==128 and core.moe_cortex.top_k_active==2,'exact original native topology')
  t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')]
  try:core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'))
  finally:d['training_ticks']=clocks(core)[0]-t[0];d['physical_ticks']+=d['training_ticks'];save()
  need(d['training_ticks']==20,'fixed original neutral teaching');freeze(core);t=clocks(core)
  try:d['warmup']=warm(core,PROMPT)
  finally:d['warmup_ticks']=clocks(core)[0]-t[0];d['physical_ticks']+=d['warmup_ticks'];save()
  need(d['warmup_ticks']==8 and eq(d['warmup'],doc['warmup']),'archival exact actual warmup frames')
  x=core.compute_stimulus_vec64(core.encode_text(PROMPT));d['extra_prep']=[];before=clocks(core);d['prep_before_weight']=learned(core)
  for i in range(32):
   st=clocks(core)
   try:z=core.life.tick(core,x,hippocampal_learning_override=False)
   finally:
    used=clocks(core)[0]-st[0];d['extra_prep_ticks']+=used;d['physical_ticks']+=used;save()
   ff=[frame(f) for f in z.zone_event_frames];need(used==1 and len(ff)==1 and ff[0]['tick']==before[0]+i+1,'actual original neutral prep tick');d['extra_prep'].extend(ff)
  d['prep_after_weight']=learned(core);save()
  need(d['extra_prep_ticks']==32 and eq(d['extra_prep'],doc['extra_prep']) and d['prep_before_weight']==doc['prep_before_weight'] and d['prep_after_weight']==doc['prep_after_weight']==lock['archive_frozen_weight_sha'],'archival exact neutral prep frames and weights')
  trees=tuple(c.dendrite for c in core.moe_cortex.columns);caps=tuple(len(valid(t)) for t in trees);oldtrees=[tree(t) for t in doc['trees']];need(tuple(BranchCodec.pin(t) for t in trees)==tuple(BranchCodec.pin(t) for t in oldtrees),'actual archived tree map/gain pins')
  w=world(SEED+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=SEED);q=QualifiedPacket.issue(m,(*HOME,'sense','agent','held-1','patient'));h0=q.validate(m).payload;need(q.packet.h_sha==lock['h_sha'] and q.packet.source_pin==lock['source_pin'],'actual archived source h')
  g=choose(q.packet.h()>0,caps,safety(chemistry(core)),active_cap=2);cc,p=build(q,m,g,trees);need(p.identity==lock['original_plan_sha'] and g.identity==lock['original_geometry_sha'] and eq(asdict(p),doc['source']['plan']) and eq(asdict(g),doc['source']['g']),'exact original immutable plan/geometry')
  l0=begin(q,m,clocks(core)[0],p.budget,p.scale);s=start(p,clocks(core)[0]);rest=scope_state(core,q,m);need(rest['clock']==lock['archive_rest_clock'] and rest['rng']==doc['rest_rng'] and eq(rest['resource'],doc['rest_resource']) and rest['weight']==lock['archive_frozen_weight_sha'],'archival exact prepared physical clock/RNG/resources/weights')
  d.update(prepared_scope=rest,archive_rest_full_owner_exact=rest['owner_sha']==lock['archive_rest_sha'],actual_original_plan_sha=p.identity,actual_tree_pins=[BranchCodec.pin(t) for t in trees],initial_ledger=asdict(l0));save()
  with core.evaluation_context():
   stim=core.compute_stimulus_vec64(core.encode_text(PROMPT));cur=scope_state(core,q,m)
   need(cur['root_sha']==lock['archive_current_root_sha'] and cur['rng']==lock['archive_current_rng'] and cur['clock']==lock['archive_rest_clock'] and cur['resource']['sha']==lock['archive_pre_resource_sha'] and eq(cur['resource'],row['pre_resource']) and cur['weight']==lock['archive_frozen_weight_sha'] and eq(chemistry(core),row['pre_chemistry']),'archival native root/RNG/clock/current actual chemistry/physiology scope mismatch')
   d.update(current_scope=cur,archive_current_full_owner_exact=cur['owner_sha']==lock['archive_current_owner_sha'],stimulus_sha=packed(stim)['sha']);safe=safety(chemistry(core));route=tuple(lock['native_route']);ss=tuple(lock['original_subset'])
   wi=solve_current(q,m,l0,trees,safe,route,p,s,g.facet_zone,g.facet_offset,cc,ss,cur['owner_sha'],cur['root_sha'],explicit=True);c=select_candidate(wi)
   need(wi['result']['sha']==lock['region_result_sha'] and c['sha']==lock['candidate_sha'],'same locked deterministic current geometry candidate')
   alt=_build_verified(q,m,l0,trees,wi,c['sha']);need(alt['plan'].identity==lock['alternate_plan_sha'] and list(alt['subset'])==lock['alternate_subset'],'exact locked alternate physical plan')
   d.update(reproduced_witness_sha=wi['sha'],archive_witness_exact=wi['sha']==lock['archive_witness_sha'],current_geometry_region_exact=True,alternate_plan=asdict(alt['plan']),alternate_mapping=alt['mapping'],alternate_candidate_sha=c['sha'],alternate_built_sha=alt['sha']);save()
  need(eq(scope_state(core,q,m),rest),'exact outside prepared owner rollback after detached current preflight')
  for label,plan,st,codecs,sel,built in [('original',p,s,cc,tuple(lock['original_subset']),None),('alternate',alt['plan'],start(alt['plan'],l0.next_tick-1),alt['codecs'],tuple(lock['alternate_subset']),alt)]:
   arm=dict(label=label,status='running');d['arms'][label]=arm;counter={k:0 for k in PHASES};save()
   def checkpoint(raw):
    with (directory/f'{SEED}.{label}.journal.jsonl').open('a') as f:f.write(json.dumps(raw,separators=(',',':'),allow_nan=False)+'\n')
   try:
    with core.evaluation_context():run_arm(core,q,m,h0,l0,g,plan,st,codecs,sel,built,label,cur,row,lock,counter,arm,save,checkpoint)
   except BaseException as ex:
    arm.update(status='engineering_failure',error=type(ex).__name__+': '+str(ex));save();raise
   finally:
    arm['counts']=counter;d['physical_ticks']+=counter['committed']+counter['next_no_drive'];d['preview_ticks']+=counter['shadow']+counter['stock_probe']+counter['active_preview'];arm['prepared_rest_rollback_exact']=eq(scope_state(core,q,m),rest);save();need(arm['prepared_rest_rollback_exact'],'exact ordinary complete prepared-root owner rollback')
   if label=='original' and arm['status']!='qualified_current_and_next_no_drive':d['status']='fixed_original_candidate_refusal';save();return
   if label=='alternate' and arm['status']!='qualified_current_and_next_no_drive':d['status']='alternate_current_refusal_no_causal_pair';save();return
  d['comparison']=compare_qualified(d['arms']['original'],d['arms']['alternate'],lock);d['status']='complete_actual_pair';save()
 except BaseException as ex:d.update(status='fixed_panel_refusal_or_engineering_failure',error=type(ex).__name__+': '+str(ex));save();raise
 finally:
  if core is not None:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--archive',type=Path,required=True);p.add_argument('--region',type=Path,required=True);p.add_argument('--lock',type=Path,required=True);a=p.parse_args();a.directory.mkdir(parents=True,exist_ok=True);run(a.assets,a.directory,a.archive,a.region,a.lock)
