#!/usr/bin/env python3
"""Actual source-only P61 read-only physical repetition/zero-slot diagnostic.

Exact Blue G13h native helpers and runtime; source admission unchanged.
"""
from __future__ import annotations
import argparse,contextlib,json,random,resource,time
from pathlib import Path
import numpy as np,torch
import run_g13h_factorial_native as donor
from source_protocol_common import canonical,sha,require
from chronology_native_bridge import tensor,digest
from chronology_motor_factorial import assignment,paired_inventory
from relative_path import ARMS,arm_plan
from native_scope import RelativeScope
from audit_g13h_factorial_native import feature_panel,qualify_panel
from run_g13e_native import committed_first_read

rn=donor.rn
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--blue',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
 root=a.blue.resolve();here=root/'experiments/knowledge_core_unification/blue_hmce_research'
 pins=json.loads((here/'G13H_V2_SOURCE_PINS.json').read_text())
 require(all(sha((root/k).read_bytes())==v for k,v in pins['blue'].items())and all(sha((a.repo/k).read_bytes())==v for k,v in pins['runtime'].items()),'exact frozen G13h source/runtime')
 for f,expected in [('native_adapter.py','7394c2fad115375691f9452fc6d22ef92d50a3713980433df780ab5bd871bd52'),('source_panel.py','e94640c8bc973a95098e34aea8103956eb756a364cf3d2963e1826150b155bfc')]:
    require(sha((root/'experiments/knowledge_core_unification/blue_hmce_native'/f).read_bytes())==expected,'exact auxiliary donor source')
 choice=donor.verify_authority_choice(json.loads((here/'G13D_3663_AUDIT.json').read_text()))
 require(choice['input_mode']==donor.INPUT_MODE,'prior source authority case')
 torch0,Flat,Pair,GenerationCase,score_raw,nr,observe=rn.ar.source(a.repo.resolve(),a.assets.resolve())
 require(torch0 is torch,'exact native runtime')
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(donor.SEED);np.random.seed(donor.SEED);torch.manual_seed(donor.SEED)
 start=time.monotonic();require(rn.ar.available()>=3145728,'bounded owner start available memory')
 def guard():require(time.monotonic()-start<2100 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded disposable native read owner')
 core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=donor.SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids);require(not core.use_ngrams,'ngram disabled')
  packet=json.loads(donor.PACKET.read_text());rows=donor.source_inventory(core,packet);source_map={r['source_id']:r for r in rows}
  pairs=paired_inventory(packet);panel_rows=[pair[0]for pair in pairs];require(len(panel_rows)==6 and all(list(r['bits'])==[0,0,0]for r in panel_rows),'fixed six raw source members')
  events0=donor.inventory(packet);side=sha(donor.PACKET.read_bytes());pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);ro=core.dendritic_plateau_readout
  with a.out.open('x')as file:
   def emit(r):file.write(canonical(r)+'\n');file.flush()
   emit(dict(stage='start',protocol='p61',seed=donor.SEED,owner=pin,W=w,tick=tick,sidecar=side,runtime=rn.ar.RUNTIME,input_choice=choice,sources=[dict(key=r['source_id'],raw_sha=r['raw_sha'],group=r['group'],split=r['split'],bits=r['bits'])for r in panel_rows],arms=list(ARMS),event_sources=events0,targets_supplied=0))
   require(len(ro.w_ca3_attractors)==0 and tick==0,'pristine empty native owner')
   obs=[]
   with nr.ExternalEvaluationBackupCache()as cache:
    for r in events0:
     guard();z,attempt=donor.observe_event_mode(core,r,source_map[r['parent_source']],donor.INPUT_MODE,nr,rn.cap,cache)
     if z is None:emit(dict(stage='event_observation_refused',source=r['source'],attempt=attempt));raise RuntimeError('source-only observation refused')
     z.validate_current();obs.append(z);emit(dict(stage='event_observation',source=r['source'],receipt_sha=z.receipt_sha,receipt=z.actual_receipt,protected=z.protected_receipt,filter=attempt['filter']))
   require(len(obs)==12 and all(z.protected_receipt['overall']for z in obs),'all 12 typed observed source events')
   ledger=donor.EventLedger()
   for i,z in enumerate(obs,1):guard();donor.admit_actual(ro,z,ledger,emit,i)
   mem=donor.source_fingerprint(ro,ledger);require(nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick,'no language writer')
   donor.assert_source_authority(ro,ledger,mem);owner=nr.digest(core);row_vectors={i:tensor(ro.w_ca3_attractors[i])for i in range(len(ro.w_ca3_attractors))}
   emit(dict(stage='common_observed_owner',owner=owner,W=w,tick=tick,source_fingerprint=mem,ledger=ledger.sha(),actual_rows=len(ro.w_ca3_attractors),writes=len(obs)))
   def panel(source,arm,phase):
    guard();require(nr.digest(core)==owner,'same exact owner at start');donor.assert_source_authority(ro,ledger,mem)
    natural=arm=='natural';cell=donor.diag_source_cell(source)if natural else arm_plan(arm)[0]+'_A'
    assign=assignment(source,cell);r=GenerationCase(source['source_id'],str(source['group']),source['raw'],('diagnostic-only',));chron=[];fl=[];po=[];motor=[];extension=[];scope=None
    with nr.ExternalEvaluationBackupCache()as cache:
     with core.evaluation_context(external_backup_cache=cache):
      with contextlib.ExitStack()as stack:
       events=stack.enter_context(rn.cap.observe_source(core,'stock'));stack.enter_context(donor.EventClauseFilterScope(core,source,donor.INPUT_MODE,fl.append).scope());stack.enter_context(donor.prep_options_scope(core,po.append));cs=stack.enter_context(donor.G13cV2Scope(core,source,ledger,chron.append,assign['dedup_mode']).scope())
       if not natural:scope=stack.enter_context(RelativeScope(core,source,cs,arm,extension.append).scope())
       else:require(assign['native_source_order']and assign['native_diagonal'],'natural baseline no physical intervention')
       ranks,receipts=stack.enter_context(observe(core,[],ids,1));gen=core.pure_neural_generate_response(source['raw'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
      end=int(core.chemistry.tick);check=nr.verify_recovered_rollout(core,r,gen,receipts,start_tick=tick,end_tick=end,max_tokens=2,recovery=1,release=True);actual=score_raw(r,gen,eos_token_id=50256,physical_ticks=end-tick,max_tokens=2,expected_vocab_count=50257);actual.update(check)
    require(nr.digest(core)==owner and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick and sha(donor.PACKET.read_bytes())==side,'exact restored source owner/W/clock')
    donor.assert_source_authority(ro,ledger,mem)
    z=dict(stage='panel',phase=phase,arm=arm,cell=cell,bare=natural,assignment=assign,key=source['source_id'],group=source['group'],split=source['split'],bits=source['bits'],source_sha=source['raw_sha'],actual=actual,ranks=ranks,receipts=receipts,events=events,chronology=chron,filter=fl,prep_options=po,motor=motor,extension=extension,owner_after=owner,W_after=w,ledger_after=ledger.sha(),source_fingerprint_after=donor.source_fingerprint(ro,ledger),targets_supplied=0)
    # Independent existing full vocab/raw decisions/physical/read receipt checker.
    z['committed_first_read']=committed_first_read(z);ft=feature_panel(z)
    if natural:
       z['proof']=qualify_panel(z,source,ledger,row_vectors)
       require(z['proof']['qualified'] and len(ft['prep_physical'])==3,'actual natural baseline qualified')
    else:
       require(scope is not None and scope.qualified and len(extension)==1 and len(ft['prep_physical'])==4,'actual matched physical prep qualified')
       t=extension[0];ps=[x for x in events if x['stage']=='physical'and x['prep']]
       require([x['tick']for x in ps]==[x['tick']for x in t['actual']] and all(x['input']==y['input']for x,y in zip(ps,t['actual'])),'actual independent CAP input equality')
       sel=[x for x in chron if x['stage']=='chronology_selected'];require(len(sel)==1 and sel[0]['qualified_source_evidence'] and sel[0]['rows']==t['source_rows'] and sel[0]['selected']==t['current_event_poles'] and all(row_vectors[i]==v for i,v in zip(t['source_rows'],t['current_event_poles'])),'actual qualified native selected row/pole bytes')
       dec=[x for x in chron if x['stage']=='chronology_decoder'];dc=[x for x in events if x['stage']=='decoder_component'];require(len(dec)==1 and dec[0]['modified']is False and dec[0]['native']==dec[0]['actual'] and dc and all(x['q']==dec[0]['actual']for x in dc),'actual downstream decoder aggregate unmodified')
       z['proof']=dict(qualified=True,source_rows=t['source_rows'],decoder=dec[0]['native']['sha256'],motor=t['actual'][-1]['input']['sha256'],concepts=po[0]['concepts'])
    z['parity_sha']=donor.signature(z);emit(z);print(source['group'],arm,phase,'first eventful',ft['event'],'winner',ranks[0].get('winner'),'ticks',actual['physical_ticks'],flush=True);return z
   before={r['source_id']:panel(r,'natural','before')for r in panel_rows}
   for r in panel_rows:
    baseline=before[r['source_id']]
    for arm in ARMS:
      z=panel(r,arm,'extension')
      require(z['proof']['source_rows']==baseline['proof']['source_rows'] and z['proof']['decoder']==baseline['proof']['decoder'] and z['proof']['concepts']==baseline['proof']['concepts'],'same actual source rows, decoder aggregate, concepts')
   after={r['source_id']:panel(r,'natural','after')for r in panel_rows}
   parity=[k for k in before if before[k]['parity_sha']==after[k]['parity_sha']]
   require(len(parity)==6,'all six exact native baseline restored')
   emit(dict(stage='terminal',status='COMPLETE_READ_ONLY_RELATIVE_PATH',seed=donor.SEED,owner=owner,W=w,tick=tick,source_fingerprint=mem,ledger=ledger.sha(),panels=84,baseline_exact=len(parity),wall=time.monotonic()-start,source_train_ticks=0,release_permitted=False,targets_supplied=0))
 finally:core.close()
if __name__=='__main__':main()
