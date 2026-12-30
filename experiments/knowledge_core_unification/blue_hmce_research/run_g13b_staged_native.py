#!/usr/bin/env python3
"""Prospective G13b actual pristine no-pole witness then observed event-only CA3 admission."""
from __future__ import annotations
import argparse,contextlib,json,random,resource,time
from pathlib import Path
import numpy as np
import torch
import run_native as rn
from source_protocol_common import canonical,sha,require
from chronology_native_bridge import ChronologyScope,tensor,digest,hook
from chronology_transition import paired_physical_audit
from run_g13_chronology_native import PACKET,source_inventory,signature,route_observation,coverage
from event_only_admission import inventory,qualify_event,admit_actual,EventBankBeforeImage,EventLedger,ledger_route_join,MEMORY_FIELDS,LANGUAGE_FIELDS
SEED=3653;EOS=50256;GROUPS=(0,1,2,4)

def cohort(packet):
 rows=packet['rows'];w=[r for r in rows if r['group']in GROUPS and r['bits'][1:]==[0,0]];require(len(w)==8 and all(sum(x['group']==g for x in w)==2 for g in GROUPS),'fixed4 exact chronology source pairs');return w

def absence(source,panel,scope):
 try:
  require(panel['actual']['physical_ticks']>0 and any(x['stage']=='physical'for x in panel['events']),'actual physical no-pole witness');canon=[r for r in scope if r['stage']=='chronology_canonical'];bpe=[r for r in scope if r['stage']=='chronology_full_bpe'];require(len(canon)==1 and canon[0]['exact']and any(r['exact']for r in bpe),'actual canonical/full BPE witness')
  cl=[r for r in panel['events']if r['stage']=='ca3_cleanup'];require(len(cl)>=3 and all(not r['candidates']and r['top_index']==-1 and r['no_match']for r in cl),'actual empty bank no-match cleanup');s=[r for r in panel['events']if r['stage']=='selected_query'];prep=[r for r in panel['events']if r['stage']=='preparation'];require(len(s)==len(prep)==1 and len(s[0]['poles'])==len(prep[0]['poles'])==1 and not any(r['stage']=='chronology_selected'for r in scope),'one actual fallback, no two source poles');return True
 except (RuntimeError,KeyError,ValueError,TypeError):return False

def observe_event_receipt(core,source,nr,cap,cache):
 """Preserve actual source-observation refusal receipts as well as qualified ones."""
 pin=nr.digest(core);W=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);canon=[];raw=source['raw'];binder=core.role_filler_binder;old=binder.rewrite_utterance_to_canonical_for_ca3
 def rewrite(s,*a,**kw):
  z=old(s,*a,**kw);canon.append((s,z));return z
 with core.evaluation_context(external_backup_cache=cache):
  with cap.observe_source(core,'stock')as events,hook(binder,'rewrite_utterance_to_canonical_for_ca3',rewrite):
   ids=list(core.encode_text(raw));q_raw=core.compute_stimulus_vec64(ids);bindings=binder.extract_slot_bindings(raw);q,poles,out=core._prepare_language_query(raw,q_raw,use_ngrams=False,enable_multi_hop=False,role_filler_bindings=bindings,fast=True,hippocampal_learning_override=False,query_preparation_mode='native')
  end=int(core.chemistry.tick)
 owner_after=nr.digest(core);W_after=nr.data_sha256(core.spiking_language_loop.w_projector);require(core.chemistry.tick==tick and owner_after==pin and W_after==W,'actual no-write source observation owner exact restoration')
 attempt=dict(actual_ids=ids,actual_canonical=canon,actual_events=events,start_tick=tick,end_tick=end,owner_before=pin,owner_after=owner_after,W_before=W,W_after=W_after)
 z=qualify_event(source,ids,canon[0][1],events,tick,end,pin,owner_after,W,W_after)if len(canon)==1 and canon[0][0]==raw else None
 return z,attempt

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();root=Path(__file__).resolve().parents[3];pins=json.loads(Path(__file__).with_name('G13B_SOURCE_PINS.json').read_text());require(all(sha((root/k).read_bytes())==v for k,v in pins['blue'].items())and all(sha((a.repo/k).read_bytes())==v for k,v in pins['runtime'].items()),'exact frozen staged source/runtime helpers')
 torch0,Flat,Pair,GenerationCase,score_raw,nr,observe=rn.ar.source(a.repo.resolve(),a.assets.resolve());require(torch0 is torch,'exact torch native provider');torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);start=time.monotonic()
 def guard():require(time.monotonic()-start<1800 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded disposable native read owner')
 core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids);packet=json.loads(PACKET.read_text());rows=source_inventory(core,packet);witness=cohort(packet);events0=inventory(packet);side=sha(PACKET.read_bytes());pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);ro=core.dendritic_plateau_readout;require(tick==0,'fresh owner no native training')
  with a.out.open('x')as file:
   def emit(r):file.write(canonical(r)+'\n');file.flush()
   emit(dict(stage='start',seed=SEED,owner=pin,W=w,tick=tick,sidecar=side,pins=pins,runtime=rn.ar.RUNTIME,witness_sources=[r['source_id']for r in witness],event_sources=events0,cases=[dict(key=r['source_id'],raw=r['raw'],raw_sha=r['raw_sha'],group=r['group'],split=r['split'],prompt_ids=r['bpe']['ids'])for r in rows],teacher_targets=0,actual_native_ca3_rows=len(ro.w_ca3_attractors),initial_memory={k:tensor(getattr(ro,k))for k in MEMORY_FIELDS},initial_language={k:digest(getattr(ro,k))for k in LANGUAGE_FIELDS},scope='source-only actual sensory observation + existing CA3 memory admission, no response trace/W training'))
   if len(ro.w_ca3_attractors)!=0:
    emit(dict(stage='terminal',status='ABSTAIN_NOT_PRISTINE_EMPTY',owner=pin,W=w,tick=tick,source_train_ticks=0,release_permitted=False));return
   def panel(arm,cohort,scope_mode='stock',ledger=None):
    owner=nr.digest(core);ww=nr.data_sha256(core.spiking_language_loop.w_projector);t0=int(core.chemistry.tick);ledsha=ledger.sha()if ledger else None;out={};scopes={}
    with nr.ExternalEvaluationBackupCache()as cache:
     for r in cohort:
      guard();ref=GenerationCase(r['source_id'],str(r['group']),r['raw'],('diagnostic-only',));sc=[]
      with core.evaluation_context(external_backup_cache=cache):
       with contextlib.ExitStack()as stack:
        events=stack.enter_context(rn.cap.observe_source(core,'stock'))
        if arm!='pristine_bare':stack.enter_context(ChronologyScope(core,r,sc.append,scope_mode).scope())
        ranks,receipts=stack.enter_context(observe(core,[],ids,1));gen=core.pure_neural_generate_response(r['raw'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
       end=int(core.chemistry.tick);check=nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=t0,end_tick=end,max_tokens=2,recovery=1,release=True);actual=score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-t0,max_tokens=2,expected_vocab_count=50257);actual.update(check)
      require(nr.digest(core)==owner and nr.data_sha256(core.spiking_language_loop.w_projector)==ww and core.chemistry.tick==t0 and sha(PACKET.read_bytes())==side and (ledger is None or ledger.sha()==ledsha),'same actual memory arm owner/W/clock/source ledger restore')
      phys=[e for e in events if e['stage']=='physical'];require([e['tick']for e in phys]==list(range(t0+1,end+1)),'actual native physical tick capture');z=dict(stage='panel',arm=arm,key=r['source_id'],split=r['split'],group=r['group'],expected=None,exact=None,actual=actual,ranks=ranks,receipts=receipts,events=events,chronology=sc,owner_after=owner,W_after=ww,sidecar_after=side,ledger_after=ledsha);z['parity_sha']=signature(z)
      if ledger is not None and scope_mode=='stock':z['ledger_route']=ledger_route_join(r,sc,z,ledger)
      emit(z);out[r['source_id']]=z;scopes[r['source_id']]=sc
    return out,scopes
   bare,_=panel('pristine_bare',witness[:2]);stock,sc=panel('pristine_witness',witness);require(all(stock[k]['parity_sha']==v['parity_sha']for k,v in bare.items()),'actual bare and wrapped normalized caller-only exact parity');absent={r['source_id']:absence(r,stock[r['source_id']],sc[r['source_id']])for r in witness};emit(dict(stage='pristine_gate',absence=absent,actual_ca3_rows=len(ro.w_ca3_attractors),parity=True,qualified=all(absent.values())))
   if not all(absent.values()):emit(dict(stage='terminal',status='ABSTAIN_PRISTINE_NO_POLE_WITNESS',owner=pin,W=w,tick=tick,source_train_ticks=0,release_permitted=False));return
   # Common actual source-only physical sensory observations, all before first write.
   obs=[]
   with nr.ExternalEvaluationBackupCache()as cache:
    for r in events0:
     guard();z,attempt=observe_event_receipt(core,r,nr,rn.cap,cache)
     if z is None:emit(dict(stage='event_observation_refused',source=r['source'],raw_sha=r['raw_sha'],attempt=attempt));continue
     z.validate_current();obs.append(z);emit(dict(stage='event_observation',source=r['source'],source_sha=r['raw_sha'],receipt_sha=z.receipt_sha,receipt=z.actual_receipt,protected=z.protected_receipt))
   emit(dict(stage='event_observation_gate',actual_qualified=len(obs),actual_full_typed=sum(x.protected_receipt['overall']for x in obs),source_physical_ticks=sum(x.actual_receipt['end_tick']-x.actual_receipt['start_tick']for x in obs),required=12))
   if len(obs)!=12:emit(dict(stage='terminal',status='ABSTAIN_EVENT_SOURCE_EVIDENCE',owner=pin,W=w,tick=tick,source_train_ticks=0,release_permitted=False));return
   image=EventBankBeforeImage(ro)
   def restore():image.restore();require(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick and sha(PACKET.read_bytes())==side,'exact pristine owner/W/tick/source packet restored')
   summary=[]
   for arm,seq in (('observed_canonical_admission',obs),('observed_reverse_admission',list(reversed(obs)))):
    guard();restore();ledger=EventLedger();emit(dict(stage='arm_start',arm=arm,owner=pin,W=w,tick=tick,ledger=ledger.sha(),observed_source_schedule=[x.source['source']for x in seq]));
    try:
     for i,z in enumerate(seq,1):guard();admit_actual(ro,z,ledger,lambda r:emit(dict(r,arm=arm)),i)
     owner=nr.digest(core);require(nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick and all(ro.episode_trace_status(i)=='missing'for i in range(len(ro.w_ca3_attractors))),'actual source-only memory writer no W or trace or clock');emit(dict(stage='memory_admission_terminal',arm=arm,owner=owner,W=w,tick=tick,ledger=ledger.sha(),ledger_rows={str(k):sorted(v)for k,v in ledger.rows.items()},writes=len(seq),actual_rows=len(ro.w_ca3_attractors),language_unchanged={k:digest(getattr(ro,k))for k in LANGUAGE_FIELDS}))
     panel0,scope0=panel(arm,witness,ledger=ledger);route=[]
     for r in witness:
      z=panel0[r['source_id']];o=route_observation(r,scope0[r['source_id']],z,owner,w)
      if o is not None and z['ledger_route']['qualified']:route.append(o)
     pairs0=paired_physical_audit(packet['certificate'],route,panel0,scope0);eligible=[r for r in pairs0 if r['axis']=='chronology'and r['qualified']];expand=len({r['group']for r in eligible})>=2;emit(dict(stage='memory_route_witness',arm=arm,qualified=len(route),qualifying_pair_groups=len({r['group']for r in eligible}),expand=expand,pairs=pairs0,attrition=[dict(source=r['source_id'],**panel0[r['source_id']]['ledger_route'])for r in witness]))
     if expand:
      more=[r for r in rows if r['source_id']not in panel0];p1,s1=panel(arm+'_expanded',more,ledger=ledger);panel0.update(p1);scope0.update(s1)
      for r in more:
       z=p1[r['source_id']];o=route_observation(r,s1[r['source_id']],z,owner,w)
       if o is not None and z['ledger_route']['qualified']:route.append(o)
     pairs=paired_physical_audit(packet['certificate'],route,panel0,scope0);keys={r[k]for r in pairs if r['qualified']and r['axis']=='chronology'for k in ('left','right')};rev={};rsc={}
     if expand and keys:rev,rsc=panel(arm+'_physical_reverse',[r for r in rows if r['source_id']in keys],'reverse',ledger)
     final=paired_physical_audit(packet['certificate'],route,panel0,scope0,rev,rsc);summ=dict(arm=arm,admitted_rows=len(ledger.rows),ambiguous_rows=sum(len(v)>1 for v in ledger.rows.values()),actual_panels=len(panel0),qualified_routes=len(route),physical_reverse_panels=len(rev),coverage=coverage(final),pairs=final);emit(dict(stage='arm_terminal',**summ));summary.append(summ)
    finally:restore();emit(dict(stage='arm_restored',arm=arm,owner=pin,W=w,tick=tick,sidecar=side))
   emit(dict(stage='terminal',status='COMPLETE_SOURCE_MEMORY_DIAGNOSTIC',owner=pin,W=w,tick=tick,source_train_ticks=0,memory_writer_updates=24,actual_event_observation_ticks=24,summary=summary,wall=time.monotonic()-start,release_permitted=False))
 finally:core.close()
if __name__=='__main__':main()
