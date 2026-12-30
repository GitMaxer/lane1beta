#!/usr/bin/env python3
"""Prospective actual R20 source-only repeated path-law qualification and motor controls."""
from __future__ import annotations
import argparse,contextlib,json,random,resource,time
from pathlib import Path
import numpy as np,torch
import run_native as rn
from source_protocol_common import canonical,sha,require
from chronology_native_bridge import tensor,digest
from run_g13_chronology_native import source_inventory,signature
from run_g13d_native import observe_event_mode
from event_only_admission import admit_actual,EventLedger,LANGUAGE_FIELDS,MEMORY_FIELDS
from source_qualified_dedup_v2 import G13cV2Scope
from chronology_typed_filter import EventClauseFilterScope
from chronology_spiking_acquisition import source_fingerprint,assert_source_authority,verify_authority_choice,prep_options_scope
from run_g13e_native import committed_first_read
from chronology_motor_factorial import assignment,OrderMotorFactorialScope
from audit_g13h_factorial_native import diag_source_cell,qualify_panel
from repeated_transition_source_r20 import SEED,inventory
from repeated_transition_evidence_r20 import natural_cell,pair_evidence,pair_receipt,calibration_receipt,candidate_cell,read_margins
from repeated_transition_scope_r20 import ARMS,TransitionMotorScope
from ordered_transition_motor_r19 import calibrate,validate_inventory,geometry,metrics
D=Path(__file__).parent;PACKET=D/'R20_REPEATED_TRANSITION_SOURCE.json';INPUT_MODE='full_descriptive'

def check_pins(repo,assets):
 root=D.parents[2];pins=json.loads((D/'R20_SOURCE_PINS.json').read_text());require(all(sha((root/k).read_bytes())==v for k,v in pins['blue'].items())and all(sha((repo/k).read_bytes())==v for k,v in pins['runtime'].items()),'exact frozen R20 Blue/runtime source pins');p=json.loads(PACKET.read_text());groups,events=inventory(p);require(p['seed']==SEED and p['groups']==groups and p['event_sources']==events and p['offline']['source_count']==48 and p['offline']['tokenizer_pins']['vocab_sha']==sha((assets/'data/gpt2/vocab.json').read_bytes())and p['offline']['tokenizer_pins']['merges_sha']==sha((assets/'data/gpt2/merges.txt').read_bytes()),'exact compact source archive and tokenizer');choice=verify_authority_choice(json.loads((D/'G13D_3663_AUDIT.json').read_text()));require(choice['input_mode']==INPUT_MODE,'prior typed source authority only, no efficacy transfer');return p,pins,choice

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',type=Path);p.add_argument('--verify-only',action='store_true');a=p.parse_args();packet,pins,choice=check_pins(a.repo,a.assets)
 if a.verify_only:print('R20 no-owner exact preflight: sources48, groups12, observed clauses24; source pins',len(pins['blue']),len(pins['runtime']));return
 require(a.out is not None and not a.out.exists(),'fresh actual output');torch0,Flat,Pair,GenerationCase,score_raw,nr,observe=rn.ar.source(a.repo.resolve(),a.assets.resolve());require(torch0 is torch,'exact native runtime');torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);start=time.monotonic();require(rn.ar.available()>=3145728,'bounded owner start available memory')
 def guard():require(time.monotonic()-start<1800 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded disposable native read owner')
 core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids);require(not core.use_ngrams,'native ngram disabled');rows=source_inventory(core,packet);source_map={r['source_id']:r for r in rows};event_sources=packet['event_sources'];side=sha(PACKET.read_bytes());pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);ro=core.dendritic_plateau_readout
  with a.out.open('x')as file:
   def emit(r):file.write(canonical(r)+'\n');file.flush()
   def finish(status,**kw):emit(dict(stage='terminal',status=status,seed=SEED,wall=time.monotonic()-start,source_train_ticks=0,release_permitted=False,targets_supplied=0,**kw))
   emit(dict(stage='start',seed=SEED,owner=pin,W=w,tick=tick,sidecar=side,pins=pins,runtime=rn.ar.RUNTIME,input_choice=choice,groups=packet['groups'],event_sources=event_sources,source_ids=[r['source_id']for r in rows],actual_native_ca3_rows=len(ro.w_ca3_attractors),initial_memory={k:tensor(getattr(ro,k))for k in MEMORY_FIELDS},initial_source_fingerprint=source_fingerprint(ro,EventLedger()),initial_language={k:digest(getattr(ro,k))for k in LANGUAGE_FIELDS},targets_supplied=0));
   if len(ro.w_ca3_attractors)!=0 or tick!=0:finish('ABSTAIN_NOT_PRISTINE_EMPTY');return
   obs=[]
   with nr.ExternalEvaluationBackupCache()as cache:
    for r in event_sources:
     guard();z,attempt=observe_event_mode(core,r,source_map[r['parent_source']],INPUT_MODE,nr,rn.cap,cache)
     if z is None:emit(dict(stage='event_observation_refused',source=r['source'],attempt=attempt));continue
     z.validate_current();obs.append(z);emit(dict(stage='event_observation',source=r['source'],receipt_sha=z.receipt_sha,receipt=z.actual_receipt,protected=z.protected_receipt,filter=attempt['filter']))
   if len(obs)!=24 or not all(z.protected_receipt['overall']for z in obs):finish('ABSTAIN_FULL_TYPED_SOURCE',observations=len(obs));return
   ledger=EventLedger();writes=[]
   def writer(z):writes.append(z);emit(z)
   for i,z in enumerate(obs,1):guard();admit_actual(ro,z,ledger,writer,i)
   mem=source_fingerprint(ro,ledger);require(nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick,'source-only event memory no native language writer');assert_source_authority(ro,ledger,mem);owner=nr.digest(core);row_vectors={i:tensor(ro.w_ca3_attractors[i])for i in range(len(ro.w_ca3_attractors))};admitted={sha(z['event_key'].encode()):z for z in writes};emit(dict(stage='common_observed_owner',owner=owner,W=w,tick=tick,source_fingerprint=mem,ledger=ledger.sha(),actual_rows=len(ro.w_ca3_attractors),writes=len(obs),language_unchanged={k:digest(getattr(ro,k))for k in LANGUAGE_FIELDS}))
   common=dict(owner=owner,W=w,tick=tick,source_fingerprint=mem)
   if len(row_vectors)!=24 or not all(z['authority']and not z['merged']for z in writes):finish('ABSTAIN_UNIQUE_SOURCE_ROWS',**common);return
   def panel(source,arm='native',pair=None,cal=None):
    guard();require(nr.digest(core)==owner,'same exact common observed owner at start');assert_source_authority(ro,ledger,mem);cell=diag_source_cell(source);assign=assignment(source,cell);r=GenerationCase(source['source_id'],str(source['group']),source['raw'],('diagnostic-only',));chron=[];fl=[];po=[];motor=[];ms=None
    with nr.ExternalEvaluationBackupCache()as cache:
     with core.evaluation_context(external_backup_cache=cache):
      with contextlib.ExitStack()as stack:
       events=stack.enter_context(rn.cap.observe_source(core,'stock'));stack.enter_context(EventClauseFilterScope(core,source,INPUT_MODE,fl.append).scope());stack.enter_context(prep_options_scope(core,po.append));cs=stack.enter_context(G13cV2Scope(core,source,ledger,chron.append,assign['dedup_mode']).scope());
       if arm=='parity':ms=stack.enter_context(OrderMotorFactorialScope(core,source,cs,cell,motor.append,read_only=True).scope())
       elif arm in ARMS:ms=stack.enter_context(TransitionMotorScope(core,source,cs,pair,cal,arm,motor.append).scope())
       else:require(arm=='native','exact predeclared arm')
       ranks,receipts=stack.enter_context(observe(core,[],ids,1));gen=core.pure_neural_generate_response(source['raw'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
      end=int(core.chemistry.tick);check=nr.verify_recovered_rollout(core,r,gen,receipts,start_tick=tick,end_tick=end,max_tokens=2,recovery=1,release=True);actual=score_raw(r,gen,eos_token_id=50256,physical_ticks=end-tick,max_tokens=2,expected_vocab_count=50257);actual.update(check)
    require(nr.digest(core)==owner and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick and sha(PACKET.read_bytes())==side,'exact restored observed owner/W/tick/sidecar');assert_source_authority(ro,ledger,mem);z=dict(stage='panel',arm=arm,cell=cell,bare=arm=='native',assignment=assign,key=source['source_id'],group=source['group'],split=source['split'],bits=source['bits'],source_sha=source['raw_sha'],actual=actual,ranks=ranks,receipts=receipts,events=events,chronology=chron,filter=fl,prep_options=po,motor=motor,owner_after=owner,W_after=w,ledger_after=ledger.sha(),source_fingerprint_after=source_fingerprint(ro,ledger),targets_supplied=0);z['committed_first_read']=committed_first_read(z);z['parity_sha']=signature(z);z=json.loads(canonical(z));emit(z);return z,ms
   native={};held_raw={};pairs={};parity={};bad=[]
   def natural(source):
    z,ms=panel(source);k=source['source_id']
    try:native[k]=natural_cell(z,source,ledger,row_vectors)
    except (RuntimeError,ValueError,TypeError,KeyError,IndexError)as e:bad.append(dict(source=k,reason=str(e)));return z
    if source['split']=='heldout':held_raw[k]=z
    return z
   for source in rows[:2]:
    a0=natural(source);b0,ms=panel(source,'parity')
    try:p=natural_cell(b0,source,ledger,row_vectors);good=bool(ms.qualified and a0['parity_sha']==b0['parity_sha'] and source['source_id']in native)
    except(RuntimeError,ValueError,TypeError,KeyError,IndexError)as e:good=False;bad.append(dict(source=source['source_id'],reason=str(e)))
    parity[source['source_id']]=good
   for source in rows[2:32]:natural(source)
   fitcal_ok=not bad and all(parity.values())and len(native)==32 and all(v['feature']['event']for v in native.values());emit(dict(stage='fit_cal_native_gate',qualified=fitcal_ok,parity=parity,qualified_sources=len(native),bad=bad))
   if not fitcal_ok:finish('ABSTAIN_FIT_CAL_NATIVE_AUTHORITY',**common);return
   for g in range(8):
    views=[r for r in rows if r['group']==g];pairs[g]=pair_evidence(g,views,native,admitted,owner,ledger.sha());emit(dict(stage='pair_evidence',receipt=pair_receipt(pairs[g])))
   cal=calibrate(tuple(pairs[g]for g in range(4)),tuple(pairs[g]for g in range(4,8)));emit(dict(stage='calibration_frozen',receipt=calibration_receipt(cal),held_source_panels_seen=0))
   for source in rows[32:]:natural(source)
   held_ok=not bad and len(native)==48 and all(v['feature']['event']for v in native.values());emit(dict(stage='held_native_gate',qualified=held_ok,qualified_sources=len(native),bad=bad))
   if not held_ok:finish('ABSTAIN_HELD_NATIVE_AUTHORITY',calibration_accepted=cal.accepted,**common);return
   held_geo={}
   for g in range(8,12):
    views=[r for r in rows if r['group']==g];pairs[g]=pair_evidence(g,views,native,admitted,owner,ledger.sha());emit(dict(stage='pair_evidence',receipt=pair_receipt(pairs[g])));held_geo[g]=geometry(cal,pairs[g]);emit(dict(stage='held_geometry',group=g,geometry=held_geo[g],metrics=[dict(rank=x.rank,adaptive=metrics(x,pairs[g]),deranged=metrics(y,pairs[g]))for x,y in cal.models]))
   validate_inventory(tuple(pairs[g]for g in range(12)));gate=cal.accepted and all(z['adaptive_activated']and all(z[k]is not None for k in ARMS)for z in held_geo.values());emit(dict(stage='motor_activation_gate',qualified=gate,calibration_accepted=cal.accepted,all_held_shams_complete=all(z['adaptive_activated']for z in held_geo.values())))
   if not gate:finish('ABSTAIN_ADAPTIVE_MOTOR',calibration_accepted=cal.accepted,**common);return
   features={'native':{k:v['feature']for k,v in native.items()if k in held_raw}};diags=[]
   for arm in ARMS:
    features[arm]={}
    for source in rows[32:]:
     k=source['source_id'];pair=pairs[source['group']];z,ms=panel(source,arm,pair,cal);require(ms.qualified,'live actual motor scope qualification');v=candidate_cell(z,held_raw[k],source,pair,cal,native[k]);features[arm][k]=v['feature'];diags.append(v['diagnostic']);emit(dict(stage='candidate_physical_audit',**v['diagnostic']))
   report=[]
   for g in range(8,12):
    views=[r for r in rows if r['group']==g];m={arm:read_margins(views,f)for arm,f in features.items()};valid=all(v['all_eventful']for v in m.values());qualified=valid and all(m['adaptive']['margin']>=m[k]['margin']+.01 for k in('native','fixed','deranged','strong_sham'));report.append(dict(group=g,margins=m,qualified=qualified))
   finish('COMPLETE_READ_ONLY_TRAJECTORY_MOTOR',calibration_accepted=True,groups=report,all_held_native_margin_gate=all(x['qualified']for x in report),candidate_panels=len(diags),**common)
 finally:core.close()
if __name__=='__main__':main()
