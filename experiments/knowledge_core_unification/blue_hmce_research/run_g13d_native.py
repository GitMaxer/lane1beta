#!/usr/bin/env python3
"""Prospective G13d actual source-only memory + clean per-facet input preservation."""
from __future__ import annotations
import argparse,contextlib,json,random,resource,time
from pathlib import Path
import numpy as np,torch
import run_native as rn
from source_protocol_common import canonical,sha,require
from chronology_native_bridge import tensor,digest,hook
from chronology_transition import paired_physical_audit
from run_g13_chronology_native import PACKET,source_inventory,signature,route_observation,coverage
from run_g13c_native import cohorts
from run_g13b_staged_native import observe_event_receipt
from event_only_admission import inventory,qualify_event,admit_actual,EventBankBeforeImage,EventLedger,ledger_route_join,MEMORY_FIELDS,LANGUAGE_FIELDS
from source_qualified_dedup_v2 import G13cV2Scope,v2_source_receipt
from chronology_typed_filter import EventClauseFilterScope,MODES
from audit_g13c_repeated_exact_bpe import repeated_view
SEED=3663;EOS=50256

def observe_event_mode(core,source,parent,mode,nr,cap,cache):
 pin=nr.digest(core);W=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);canon=[];raw=source['raw'];binder=core.role_filler_binder;old=binder.rewrite_utterance_to_canonical_for_ca3;fl=[]
 def rewrite(s,*a,**kw):
  z=old(s,*a,**kw);canon.append((s,z));return z
 with core.evaluation_context(external_backup_cache=cache):
  with cap.observe_source(core,'stock')as events,EventClauseFilterScope(core,parent,mode,fl.append,event=source).scope(),hook(binder,'rewrite_utterance_to_canonical_for_ca3',rewrite):
   ids=list(core.encode_text(raw));q_raw=core.compute_stimulus_vec64(ids);bindings=binder.extract_slot_bindings(raw);q,poles,out=core._prepare_language_query(raw,q_raw,use_ngrams=False,enable_multi_hop=False,role_filler_bindings=bindings,fast=True,hippocampal_learning_override=False,query_preparation_mode='native')
  end=int(core.chemistry.tick)
 owner_after=nr.digest(core);W_after=nr.data_sha256(core.spiking_language_loop.w_projector);require(core.chemistry.tick==tick and owner_after==pin and W_after==W,'actual no-write source observation owner exact restoration');attempt=dict(actual_ids=ids,actual_canonical=canon,actual_events=events,start_tick=tick,end_tick=end,owner_before=pin,owner_after=owner_after,W_before=W,W_after=W_after,filter=fl);z=qualify_event(source,ids,canon[0][1],events,tick,end,pin,owner_after,W,W_after)if len(canon)==1 and canon[0][0]==raw else None;return z,attempt

def actual_route(source,sc,panel,owner,w):
 """Preregistered repeated exact identical BPE criterion from additive G13c audit."""
 try:view,rec=repeated_view(source,sc)
 except(RuntimeError,KeyError,ValueError,TypeError):return None,None
 return route_observation(source,view,panel,owner,w),rec

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();root=Path(__file__).resolve().parents[3];pins=json.loads(Path(__file__).with_name('G13D_SOURCE_PINS.json').read_text());require(all(sha((root/k).read_bytes())==v for k,v in pins['blue'].items())and all(sha((a.repo/k).read_bytes())==v for k,v in pins['runtime'].items()),'exact frozen G13d source/runtime helpers');torch0,Flat,Pair,GenerationCase,score_raw,nr,observe=rn.ar.source(a.repo.resolve(),a.assets.resolve());require(torch0 is torch,'exact native runtime');torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);start=time.monotonic()
 def guard():require(time.monotonic()-start<1800 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded disposable native read owner')
 core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids);packet=json.loads(PACKET.read_text());rows=source_inventory(core,packet);witness,_=cohorts(packet);events0=inventory(packet);source_map={r['source_id']:r for r in rows};side=sha(PACKET.read_bytes());pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);ro=core.dendritic_plateau_readout;require(tick==0,'fresh owner no native training')
  with a.out.open('x')as file:
   def emit(r):file.write(canonical(r)+'\n');file.flush()
   emit(dict(stage='start',seed=SEED,owner=pin,W=w,tick=tick,sidecar=side,pins=pins,runtime=rn.ar.RUNTIME,witness_sources=[r['source_id']for r in witness],event_sources=events0,cases=[dict(key=r['source_id'],raw=r['raw'],raw_sha=r['raw_sha'],group=r['group'],split=r['split'],prompt_ids=r['bpe']['ids'],strict_v2_source_receipt_sha=v2_source_receipt(r)['receipt_sha'])for r in rows],teacher_targets=0,actual_native_ca3_rows=len(ro.w_ca3_attractors),initial_memory={k:tensor(getattr(ro,k))for k in MEMORY_FIELDS},initial_language={k:digest(getattr(ro,k))for k in LANGUAGE_FIELDS},modes=MODES,scope='actual source-only per-facet preservation/matched clean source occurrence shams; no teacher/W/trace'))
   if len(ro.w_ca3_attractors)!=0:emit(dict(stage='terminal',status='ABSTAIN_NOT_PRISTINE_EMPTY',owner=pin,W=w,tick=tick,source_train_ticks=0,release_permitted=False));return
   image=EventBankBeforeImage(ro);summaries={};obs_total=0;writes_total=0
   def restore():image.restore();require(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick and sha(PACKET.read_bytes())==side,'exact pristine owner/W/tick/source packet restored')
   def panel(arm,filter_mode,dedup_mode,ledger,bare=False):
    owner=nr.digest(core);ww=nr.data_sha256(core.spiking_language_loop.w_projector);t0=int(core.chemistry.tick);ledsha=ledger.sha();out={};scopes={};routes=[]
    with nr.ExternalEvaluationBackupCache()as cache:
     for r in (witness[:2]if bare else witness):
      guard();ref=GenerationCase(r['source_id'],str(r['group']),r['raw'],('diagnostic-only',));sc=[];fl=[]
      with core.evaluation_context(external_backup_cache=cache):
       with contextlib.ExitStack()as stack:
        events=stack.enter_context(rn.cap.observe_source(core,'stock'));
        if not bare:stack.enter_context(EventClauseFilterScope(core,r,filter_mode,fl.append).scope());stack.enter_context(G13cV2Scope(core,r,ledger,sc.append,dedup_mode).scope())
        ranks,receipts=stack.enter_context(observe(core,[],ids,1));gen=core.pure_neural_generate_response(r['raw'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
       end=int(core.chemistry.tick);check=nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=t0,end_tick=end,max_tokens=2,recovery=1,release=True);actual=score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-t0,max_tokens=2,expected_vocab_count=50257);actual.update(check)
      require(nr.digest(core)==owner and nr.data_sha256(core.spiking_language_loop.w_projector)==ww and core.chemistry.tick==t0 and sha(PACKET.read_bytes())==side and ledger.sha()==ledsha,'same actual memory owner/W/clock/source ledger restore');phys=[e for e in events if e['stage']=='physical'];require([e['tick']for e in phys]==list(range(t0+1,end+1)),'actual native physical tick capture');z=dict(stage='panel',arm=arm,filter_mode=filter_mode,dedup_mode=dedup_mode,key=r['source_id'],split=r['split'],group=r['group'],expected=None,exact=None,actual=actual,ranks=ranks,receipts=receipts,events=events,chronology=sc,filter=fl,owner_after=owner,W_after=ww,sidecar_after=side,ledger_after=ledsha);z['parity_sha']=signature(z);z['ledger_route']=ledger_route_join(r,sc,z,ledger)if not bare else None;o,rec=actual_route(r,sc,z,owner,ww)if not bare else (None,None);z['repeat_exact_bpe']=rec;z['qualified_route']=o is not None and z['ledger_route']['qualified'];
      if z['qualified_route']:routes.append(o)
      emit(z);out[r['source_id']]=z;scopes[r['source_id']]=sc
    pairs=paired_physical_audit(packet['certificate'],routes,out,scopes);s=dict(actual_panels=len(out),qualified_routes=len(routes),fully_typed_routes=sum(bool((r['ledger_route']or{}).get('typed_source_evidence'))and r['qualified_route']for r in out.values()),coverage=coverage(pairs),pairs=pairs);emit(dict(stage='mode_read_terminal',arm=arm,filter_mode=filter_mode,dedup_mode=dedup_mode,owner=owner,ledger=ledsha,**s));return s,out
   for mode in MODES:
    guard();restore();ledger=EventLedger();obs=[];emit(dict(stage='mode_start',mode=mode,owner=pin,W=w,tick=tick))
    try:
     with nr.ExternalEvaluationBackupCache()as cache:
      bare_obs={}
      if mode=='stock':
       for r in events0[:2]:
        guard();z,attempt=observe_event_receipt(core,r,nr,rn.cap,cache);require(z is not None,'true native bare source observation authority');bare_obs[r['source']]=z;emit(dict(stage='bare_event_observation',source=r['source'],receipt_sha=z.receipt_sha,receipt=z.actual_receipt,protected=z.protected_receipt))
      for r in events0:
       guard();z,attempt=observe_event_mode(core,r,source_map[r['parent_source']],mode,nr,rn.cap,cache)
       if z is None:emit(dict(stage='event_observation_refused',mode=mode,source=r['source'],raw_sha=r['raw_sha'],attempt=attempt));continue
       z.validate_current();
       if r['source']in bare_obs:
        b=bare_obs[r['source']];clean=lambda q:[{k:v for k,v in x.items()if k!='caller'}for x in q];require(torch.equal(z.actual_q,b.actual_q)and z.actual_retained==b.actual_retained and clean(z.actual_receipt['actual_events'])==clean(b.actual_receipt['actual_events']),'true native bare same actual q/retained/physical source observation parity')
       obs.append(z);emit(dict(stage='event_observation',mode=mode,source=r['source'],source_sha=r['raw_sha'],receipt_sha=z.receipt_sha,receipt=z.actual_receipt,protected=z.protected_receipt,filter=attempt['filter']))
     obs_total+=len(obs);stat=dict(qualified_observations=len(obs),full_typed_observations=sum(x.protected_receipt['overall']for x in obs),ref_complete=sum(all(x.protected_receipt['fields'][k]['complete']for k in ('sender.ref','recipient.ref'))for x in obs),mass_complete=sum(all(x.protected_receipt['fields'][k]['complete']for k in ('sender.mass','recipient.mass'))for x in obs),source_physical_ticks=sum(x.actual_receipt['end_tick']-x.actual_receipt['start_tick']for x in obs),required=12);emit(dict(stage='event_observation_gate',mode=mode,**stat))
     if len(obs)!=12:summaries[mode]=dict(status='ABSTAIN_EVENT_SOURCE_EVIDENCE',**stat);continue
     for i,z in enumerate(obs,1):guard();admit_actual(ro,z,ledger,lambda r:emit(dict(r,mode=mode)),i);writes_total+=1
     owner=nr.digest(core);require(nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick and all(ro.episode_trace_status(i)=='missing'for i in range(len(ro.w_ca3_attractors))),'actual source-only writer no W or trace or clock');mem=dict(actual_rows=len(ro.w_ca3_attractors),ambiguous_rows=sum(len(v)>1 for v in ledger.rows.values()),writes=len(obs));emit(dict(stage='memory_admission_terminal',mode=mode,owner=owner,W=w,tick=tick,ledger=ledger.sha(),ledger_rows={str(k):sorted(v)for k,v in ledger.rows.items()},language_unchanged={k:digest(getattr(ro,k))for k in LANGUAGE_FIELDS},**mem));
     if mode=='stock':
      bare_summary,bare=panel('true_native_stock_bare','stock','stock',ledger,True);st_summary,stock=panel('true_native_stock_read','stock','stock',ledger);require(all(stock[k]['parity_sha']==v['parity_sha']for k,v in bare.items()),'actual native bare same physical/read/full score parity');summaries['true_native_stock_read']=st_summary;emit(dict(stage='true_stock_parity',read_pairs=len(bare),event_pairs=len(bare_obs),exact=True))
     arm_summary,_=panel(mode,mode,'source_qualified',ledger);summaries[mode]=dict(status='COMPLETE',**stat,**mem,**arm_summary)
    finally:restore();emit(dict(stage='mode_restored',mode=mode,owner=pin,W=w,tick=tick,sidecar=side))
   emit(dict(stage='terminal',status='COMPLETE_MIXED_SOURCE_AUTHORITY_DIAGNOSTIC',owner=pin,W=w,tick=tick,source_train_ticks=0,memory_writer_updates=writes_total,actual_event_observations=obs_total,summary=summaries,wall=time.monotonic()-start,release_permitted=False))
 finally:core.close()
if __name__=='__main__':main()
