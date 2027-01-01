"""Fresh prospective full-route stock-only same-fact geometry selection.
Three fixed owners; shared actual prefix, two independent complete arms;
no default activation or execution before review.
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
from experiments.knowledge_core_unification.yellow.y434.calibration import clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y448.run import learned
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpair
from experiments.knowledge_core_unification.yellow.y508.capture import warm,freeze
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,choices,propose
from experiments.knowledge_core_unification.yellow.y558.run import chemistry,safety,PROMPT
from experiments.knowledge_core_unification.yellow.y558.audit import eq
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,validate,finish
from experiments.knowledge_core_unification.yellow.y563.run import advance as old_advance
from experiments.knowledge_core_unification.yellow.y564.frontier import solve_current as initial_region,detached_plan as initial_plan
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y561.staged import Scope
from experiments.knowledge_core_unification.yellow.y590.frontier import need
from experiments.knowledge_core_unification.yellow.y593.native import execute_current
from experiments.knowledge_core_unification.yellow.y593.run import scope_state
from experiments.knowledge_core_unification.yellow.y596.run import rollback_preview
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from .custody import suffix,advance
from .policy import reference_spec,alternatives,select_reference,select_dynamic
from .observe import stock_proof
SEEDS=(28581,28583,28587);ARMS=('stock_reference','same_fact_dynamic');PHASES=('shadow','reference_stock','alternative_stock','committed')

def pair_result(a,b):
 """Only complete both arms are allowed to show branch-dose comparison.
 Whole-route exact branch savings and elapsed tradeoff reported separately.
 """
 ca=a['status']=='qualified_complete_field';cb=b['status']=='qualified_complete_field';out=dict(status='both_complete' if ca and cb else 'dynamic_only_complete' if cb else 'reference_only_complete' if ca else 'both_refused',whole_route_dose_comparison_available=ca and cb,reference_complete=ca,dynamic_complete=cb,reference_actual_committed=a['counts']['committed'],dynamic_actual_committed=b['counts']['committed'],reference_speculative=sum(a['counts'][k] for k in PHASES[:-1]),dynamic_speculative=sum(b['counts'][k] for k in PHASES[:-1]),dynamic_geometry_epochs=b['remaps'],dynamic_same_current_saving_units=b['same_current_saving_units'],physical_authority=False,energy_authority=False)
 if ca and cb:
  am,bm=F(*a['final_ledger']['spent']),F(*b['final_ledger']['spent']);out.update(reference_total_actual_branch=list(a['final_ledger']['spent']),dynamic_total_actual_branch=list(b['final_ledger']['spent']),actual_total_branch_saving_units=int((am-bm)*2**22),actual_total_branch_saving_percent=float((am-bm)/am*100),dynamic_no_more_committed_ticks=b['counts']['committed']<=a['counts']['committed'],strict_branch_dose_benefit_no_elapsed_penalty=bool(bm<am and b['counts']['committed']<=a['counts']['committed']),reference_error=a['max_error'],dynamic_error=b['max_error'])
 if b['remaps']==0:
  out['no_remap_actual_selected_raw_trajectory_equal']=[digest(x['actual']) for x in a['records']]==[digest(x['actual']) for x in b['records']];need(out['no_remap_actual_selected_raw_trajectory_equal'],'no geometry changes must reproduce same actual selected raw path')
 return out

def run_arm(core,q,m,h0,l,p,s,cc,mp,trees,trees_raw,x,cur0,label,arm,save,checkpoint):
 need(eq(scope_state(core,q,m),cur0),'both full-route arms exact same actual post-prefix owner/root');arm['start_scope']=cur0;arm['start_ledger']=asdict(l);arm['start_plan']=asdict(p);arm['start_mapping']=mp;arm['status']='running';arm['records']=[];arm['remaps']=0;arm['same_current_saving_units']=0;cnt=arm['counts'];begin_wall=time.perf_counter();oldv,olds=validate(q,m,l);save()
 try:
  while True:
   v,seen=validate(q,m,l)
   if np.array_equal(seen,q.packet.h()>0):arm['status']='qualified_complete_field';break
   if l.next_tick>l.start_tick+l.max_ticks:arm['status']='global_absolute_horizon_refusal';break
   if unpair(l.spent)==unpair(l.budget):arm['status']='global_represented_budget_refusal';break
   if s.status!='running':arm['status']='current_plan_terminal_refusal';break
   bound=suffix(q,m,l,trees,p,s,cc,mp);cur=scope_state(core,q,m);safe=safety(chemistry(core));need(cur['clock']==[l.next_tick-1]*2 and cur['weight']==cur0['weight'] and q.validate(m).payload==h0 and getattr(core,'external_sleep_phase_fn',None) is None,'actual current owner/clock frozen factual source and learned weights');require_quiescent_prediction_credit(core.spiking_language_loop,'Y600 full route current group')
   row=dict(tick=l.next_tick,current=cur,safe=list(safe),pre_suffix=bound,pre_ledger_seal=l.seal,plan_sha=p.identity,reference=[],alternatives=[],status='observing');arm['records'].append(row);save()
   sh=rollback_preview(core,q,m,p,s,cc,x,propose(p,s,safe,(),'correct'),cur,'shadow',cnt,checkpoint);route=tuple(sh['raw']['receipt']['frame']['active']);row['shadow']=sh;row['route']=list(route);save()
   opts=[reference_spec(q,m,l,trees,p,s,cc,mp,z['subset'],cur,safe,route) for z in choices(p,s,safe) if set(z['subset'])<=set(route)];refobs=[];all_receipts={}
   for spec in opts:
    sp=rollback_preview(core,q,m,p,s,cc,x,propose(p,s,safe,tuple(spec['subset']),'correct'),cur,'reference_stock',cnt,checkpoint,probe_stock=True);pr=stock_proof(spec,sp,cur,p,s,cc,trees_raw,safe,route);row['reference'].append(dict(spec=spec,stock=sp,proof=pr));refobs.append(pr);all_receipts[spec['id']]=sp;save()
   ref=select_reference(opts,refobs);row['reference_id']=ref['id'] if ref else None;selected=ref;chosen=(p,s,cc,mp,bound);selected_receipt=all_receipts[ref['id']] if ref else sh
   if ref is not None and label=='same_fact_dynamic':
    ro=next(z for z in refobs if z['id']==ref['id']);altern,region,w=alternatives(q,m,l,trees,p,s,cc,mp,ref,ro,cur,safe,route);row['region']=region;row['region_result_sha']=w['result']['sha'];save();ao=[];altplan={}
    for spec,pp,st,codes,mapping,sw,built in altern:
     sp=rollback_preview(core,q,m,pp,st,codes,x,propose(pp,st,safe,tuple(spec['subset']),'correct'),cur,'alternative_stock',cnt,checkpoint,probe_stock=True);pr=stock_proof(spec,sp,cur,pp,st,codes,trees_raw,safe,route);row['alternatives'].append(dict(spec=spec,stock=sp,proof=pr,plan=asdict(pp),mapping=mapping,suffix=sw));ao.append(pr);altplan[spec['id']]=(spec,pp,st,codes,mapping,sw);all_receipts[spec['id']]=sp;save()
    selection=select_dynamic(ref,ro,region,ao);row['selection']=selection;save()
    if selection['selected_id']!=ref['id']:
     selected,pp,st,codes,mapping,sw=altplan[selection['selected_id']];chosen=(pp,st,codes,mapping,sw);selected_receipt=all_receipts[selected['id']]
   pp,st,codes,mapping,sw=chosen;sub=tuple(selected['subset']) if selected else ();row['selected_id']=selected['id'] if selected else None;row['selected_plan_sha']=pp.identity;row['selected_preview_sha']=selected_receipt['sha'];need(eq(scope_state(core,q,m),cur),'complete exact current owner before separate actual selected stock commitment');require_quiescent_prediction_credit(core.spiking_language_loop,'Y600 actual selected route commit');decision=propose(pp,st,safe,sub,'correct');sc=Scope(**selected_receipt['scope']);_,actual=execute_current(core,q,m,codes,pp,st,x,decision,sc,'committed',cnt,checkpoint,None,bool(selected),cur['resource']);row['actual']=actual;row['actual_scope']=dict(owner_sha=sc.owner_sha,root_sha=sc.root_sha,tick=sc.tick,action_sha=sc.action_sha);save()
   # Never continue or claim a positive factual read on native divergence.
   need(digest(actual)==selected_receipt['sha'] and actual['actual_tonic_units']==0 and (all(actual['receipt']['qualified'][z] for z in sub) if selected else not any(actual['receipt']['qualified'])),'actual independently committed exact selected raw native stock receipt')
   after,ns,cust=advance(q,m,l,trees,pp,st,codes,mapping,actual['receipt'],row['actual_scope'],cur['owner_sha'],cur['root_sha'],route,safe,sw);need(cust['full_requested'] if selected else cust['actual_added_count']==0 and F(*cust['actual_spent'])==0,'actual required whole facts or no-drive custody')
   if selected:need(cust['actual_added_sha']==selected['requested_facts_sha'] and F(*cust['actual_spent'])*2**22==selected['current_mass_units'],'exact literal actual positive fact set and represented stock dose')
   changed=bool(ref and selected and selected['id']!=ref['id']);row['remapped']=changed
   if changed:arm['remaps']+=1;arm['same_current_saving_units']+=row['selection']['current_nominal_saving_units']
   row.update(custody=cust,post_ledger=asdict(after),post_state=asdict(ns),status='actual_committed_raw_parity_exact');l,p,s,cc,mp=after,pp,ns,codes,mapping;save()
  finalv,finals=validate(q,m,l);need(finalv[olds].tobytes()==oldv[olds].tobytes() and np.all(finals[olds]) and q.validate(m).payload==h0 and learned(core)==cur0['weight'],'unchanged old measured facts and h/learned weights through full route')
  arm.update(final_ledger=asdict(l),observed=int(finals.sum()),required=int((q.packet.h()>0).sum()),max_error=float(np.max(abs(finalv-q.packet.h()))),final_scope=scope_state(core,q,m),old_prefix_bitwise=True,whole_route_actual_stock_only=True);save()
 finally:arm['wall_seconds']=time.perf_counter()-begin_wall;save()

def run(seed,assets,directory):
 need(seed in SEEDS,'predeclared fresh owner only');out=directory/f'{seed}.json';need(not out.exists(),'one attempt per fresh owner, no replacement');d=dict(seed=seed,status='running',scope='fresh full-route same original factual whole-facet stock-only geometry arbitration after actual shared prefix',physical_ticks=0,preview_ticks=0,training_ticks=0,warmup_ticks=0,prefix_counts=dict(committed=0,preview=0),arms={});core=None
 def save():
  d['physical_ticks']=d['training_ticks']+d['warmup_ticks']+d['prefix_counts']['committed']+sum(a['counts']['committed'] for a in d['arms'].values());d['preview_ticks']=d['prefix_counts']['preview']+sum(sum(a['counts'][k] for k in PHASES[:-1]) for a in d['arms'].values());tmp=out.with_suffix('.partial');tmp.write_text(json.dumps(d,separators=(',',':'),allow_nan=False));tmp.replace(out)
 def checkpoint(raw):
  with (directory/f'{seed}.journal.jsonl').open('a') as f:f.write(json.dumps(raw,separators=(',',':'),allow_nan=False)+'\n')
  save()
 save()
 try:
  torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
  for n,pin in ASSETS.items():need(sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin,'actual GPT2 assets')
  core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,128),speech_representation='coincidence',collect_telemetry=False);need(core.moe_cortex.n_columns==4 and core.moe_cortex.top_k_active==2,'actual native topology')
  t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')]
  try:core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'))
  finally:d['training_ticks']=clocks(core)[0]-t[0];save()
  need(d['training_ticks']==20,'fixed neutral training');freeze(core);t=clocks(core)
  try:d['warmup']=warm(core,PROMPT)
  finally:d['warmup_ticks']=clocks(core)[0]-t[0];save()
  need(d['warmup_ticks']==8,'fixed actual warmup');trees=tuple(c.dendrite for c in core.moe_cortex.columns);caps=tuple(len(valid(t)) for t in trees);trees_raw=[dict(w_syn=packed(t.w_syn),mask=packed(t.mask),cascade=packed(t.w_branch_cascade),d=t.d,k=t.k,enable_deep_7level=bool(t.enable_deep_7level)) for t in trees]
  w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);name=sorted(w.states)[1];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));h0=q.validate(m).payload;rest=scope_state(core,q,m);g=choose(q.packet.h()>0,caps,safety(chemistry(core)),active_cap=2);cc0,p0=build(q,m,g,trees,budget_multiple=1.);need(p0.nominal==p0.budget,'immutable one nominal branch global budget');d.update(source=name,source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,capacities=caps,trees=trees_raw,tree_pins=[BranchCodec.pin(t) for t in trees],weight=rest['weight'],prepared_scope=rest,initial_chemistry=chemistry(core),geometry=asdict(g),plan=asdict(p0));save()
  with core.evaluation_context():
   s0=start(p0,rest['clock'][0]);l0=begin(q,m,rest['clock'][0],p0.budget,p0.scale);prefix=[];steps=[];ll=l0
   for _ in range(4):
    if s0.status!='running':break
    s0,r=old_advance(core,q,m,cc0,p0,s0,'correct',d['prefix_counts'],checkpoint,1);steps.append(r);prefix.extend(z['receipt'] for z in r['records']);d['prefix_steps']=steps;save()
    if not r['records']:break
    ll=append_epoch(q,m,l0,g,p0,prefix)
    if validate(q,m,ll)[1].any():break
   vv,seen=validate(q,m,ll);pending=(q.packet.h()>0)&~seen;d.update(prefix_ledger=asdict(ll),prefix_observed=int(seen.sum()),prefix_scope=scope_state(core,q,m));save()
   if not prefix or not seen.any() or not pending.any() or s0.status!='running':d['status']='shared_prefix_admission_refusal';save()
   else:
    block=min(g.facet_zone[i] for i in np.flatnonzero(pending.any(axis=1)));old=chemistry(core);need(all(safety(old)),'fixed controlled perturbation starts safe all zones')
    with torch.no_grad():core.chemistry.zone_atp[block]=.20;core.chemistry.zone_ado[block]=.80
    ch=chemistry(core);safe=safety(ch);need(safe==tuple(i!=block for i in range(4)) and learned(core)==rest['weight'],'only same controlled actual local block, frozen learned weights');d.update(blocked_zone=block,controlled_chemistry=ch,controlled_scope=scope_state(core,q,m));witness=initial_region(q,m,ll,trees,safe);d['initial_residual_witness']=witness;save()
    if witness['result']['status'] not in ('baseline_feasible','alternate_detached_feasible'):d['status']='shared_residual_admission_refusal';save()
    else:
     det=initial_plan(q,m,ll,trees,safe,witness);cc,p=det['codecs'],det['plan'];c=witness['result']['selected'];mp=dict(facet_zone=c['facet_zone'],facet_offset=c['facet_offset']);s=start(p,ll.next_tick-1);bound=suffix(q,m,ll,trees,p,s,cc,mp);x=core.compute_stimulus_vec64(core.encode_text(PROMPT));cur0=scope_state(core,q,m);d.update(shared_scope=cur0,shared_plan=asdict(p),shared_mapping=mp,shared_suffix=bound,stimulus=packed(x));save();baseline=core.export_runtime_state()
     for label in ARMS:
      arm=dict(label=label,counts={k:0 for k in PHASES});d['arms'][label]=arm;save()
      try:run_arm(core,q,m,h0,ll,p,s,cc,mp,trees,trees_raw,x,cur0,label,arm,save,checkpoint)
      finally:core.load_runtime_state(baseline,remove_missing_attributes=True,_transactional=False);arm['shared_owner_rollback_exact']=eq(scope_state(core,q,m),cur0);save();need(arm['shared_owner_rollback_exact'],'exact complete shared post-prefix owner rollback between full routes')
     d['comparison']=pair_result(d['arms']['stock_reference'],d['arms']['same_fact_dynamic']);d['status']='complete_paired_attempt';save()
  d['prepared_rest_rollback_exact']=eq(scope_state(core,q,m),rest);save();need(d['prepared_rest_rollback_exact'],'exact complete prepared owner rollback')
 except BaseException as ex:d.update(status='engineering_failure',error=type(ex).__name__+': '+str(ex));save();raise
 finally:
  if core is not None:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();a.directory.mkdir(parents=True,exist_ok=True);run(a.seed,a.assets,a.directory)
