#!/usr/bin/env python3
"""Prospective G13c actual fresh owner, source-only observation/writer once; paired retrieval arms."""
from __future__ import annotations
import argparse,contextlib,json,random,resource,time
from pathlib import Path
import numpy as np,torch
import run_native as rn
from source_protocol_common import canonical,sha,require
from chronology_native_bridge import ChronologyScope,tensor,digest
from chronology_transition import paired_physical_audit
from run_g13_chronology_native import PACKET,source_inventory,signature,route_observation,coverage
from run_g13b_staged_native import absence,observe_event_receipt
from event_only_admission import inventory,admit_actual,EventBankBeforeImage,EventLedger,ledger_route_join,MEMORY_FIELDS,LANGUAGE_FIELDS
from source_qualified_dedup import G13cScope,MODES
SEED=3659;EOS=50256

def cohorts(packet):
 rows=packet['rows'];w=[r for r in rows if r['bits'][1:]==[0,0]];extra=[r for r in rows if r['bits'][1:]==([1,0]if r['group']%2==0 else[0,1])];require(len(w)==len(extra)==12 and all(sum(r['group']==g for r in w)==sum(r['group']==g for r in extra)==2 for g in range(6)),'exact source factorial group AB/BA');return w,extra

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();root=Path(__file__).resolve().parents[3];pins=json.loads(Path(__file__).with_name('G13C_SOURCE_PINS.json').read_text());require(all(sha((root/k).read_bytes())==v for k,v in pins['blue'].items())and all(sha((a.repo/k).read_bytes())==v for k,v in pins['runtime'].items()),'exact frozen G13c source/runtime/helpers')
 torch0,Flat,Pair,GenerationCase,score_raw,nr,observe=rn.ar.source(a.repo.resolve(),a.assets.resolve());require(torch0 is torch,'exact native runtime');torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);start=time.monotonic()
 def guard():require(time.monotonic()-start<1800 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded disposable native read owner')
 core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids);packet=json.loads(PACKET.read_text());rows=source_inventory(core,packet);witness,extra=cohorts(packet);events0=inventory(packet);side=sha(PACKET.read_bytes());pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);ro=core.dendritic_plateau_readout;require(tick==0,'fresh owner no native training')
  with a.out.open('x')as file:
   def emit(r):file.write(canonical(r)+'\n');file.flush()
   emit(dict(stage='start',seed=SEED,owner=pin,W=w,tick=tick,sidecar=side,pins=pins,runtime=rn.ar.RUNTIME,witness_sources=[r['source_id']for r in witness],extra_sources=[r['source_id']for r in extra],event_sources=events0,cases=[dict(key=r['source_id'],raw=r['raw'],raw_sha=r['raw_sha'],group=r['group'],split=r['split'],prompt_ids=r['bpe']['ids'])for r in rows],teacher_targets=0,actual_native_ca3_rows=len(ro.w_ca3_attractors),initial_memory={k:tensor(getattr(ro,k))for k in MEMORY_FIELDS},initial_language={k:digest(getattr(ro,k))for k in LANGUAGE_FIELDS},scope='native observed source-only memory + first-clause duplicate decision, no response trace/W training'))
   def terminal(status,**kw):emit(dict(stage='terminal',status=status,owner=pin,W=w,tick=tick,source_train_ticks=0,release_permitted=False,wall=time.monotonic()-start,**kw))
   if len(ro.w_ca3_attractors)!=0:terminal('ABSTAIN_NOT_PRISTINE_EMPTY');return
   def panel(arm,cohort,mode=None,ledger=None):
    owner=nr.digest(core);ww=nr.data_sha256(core.spiking_language_loop.w_projector);t0=int(core.chemistry.tick);ledsha=ledger.sha()if ledger else None;out={};scopes={}
    with nr.ExternalEvaluationBackupCache()as cache:
     for r in cohort:
      guard();ref=GenerationCase(r['source_id'],str(r['group']),r['raw'],('diagnostic-only',));sc=[]
      with core.evaluation_context(external_backup_cache=cache):
       with contextlib.ExitStack()as stack:
        events=stack.enter_context(rn.cap.observe_source(core,'stock'))
        if ledger is not None:stack.enter_context(G13cScope(core,r,ledger,sc.append,mode).scope())
        elif arm!='pristine_bare':stack.enter_context(ChronologyScope(core,r,sc.append,'stock').scope())
        ranks,receipts=stack.enter_context(observe(core,[],ids,1));gen=core.pure_neural_generate_response(r['raw'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
       end=int(core.chemistry.tick);check=nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=t0,end_tick=end,max_tokens=2,recovery=1,release=True);actual=score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-t0,max_tokens=2,expected_vocab_count=50257);actual.update(check)
      require(nr.digest(core)==owner and nr.data_sha256(core.spiking_language_loop.w_projector)==ww and core.chemistry.tick==t0 and sha(PACKET.read_bytes())==side and(ledger is None or ledger.sha()==ledsha),'same actual memory owner/W/clock/source ledger restore')
      phys=[e for e in events if e['stage']=='physical'];require([e['tick']for e in phys]==list(range(t0+1,end+1)),'actual native physical tick capture');z=dict(stage='panel',arm=arm,mode=mode,key=r['source_id'],split=r['split'],group=r['group'],expected=None,exact=None,actual=actual,ranks=ranks,receipts=receipts,events=events,chronology=sc,owner_after=owner,W_after=ww,sidecar_after=side,ledger_after=ledsha);z['parity_sha']=signature(z)
      if ledger is not None:z['ledger_route']=ledger_route_join(r,sc,z,ledger)
      emit(z);out[r['source_id']]=z;scopes[r['source_id']]=sc
    return out,scopes
   bare,_=panel('pristine_bare',witness[:2]);stock,sc=panel('pristine_witness',witness);require(all(stock[k]['parity_sha']==v['parity_sha']for k,v in bare.items()),'actual bare and observed exact parity');absent={r['source_id']:absence(r,stock[r['source_id']],sc[r['source_id']])for r in witness};emit(dict(stage='pristine_gate',absence=absent,actual_ca3_rows=len(ro.w_ca3_attractors),parity=True,qualified=all(absent.values())))
   if not all(absent.values()):terminal('ABSTAIN_PRISTINE_NO_POLE_WITNESS');return
   obs=[]
   with nr.ExternalEvaluationBackupCache()as cache:
    for r in events0:
     guard();z,attempt=observe_event_receipt(core,r,nr,rn.cap,cache)
     if z is None:emit(dict(stage='event_observation_refused',source=r['source'],raw_sha=r['raw_sha'],attempt=attempt));continue
     z.validate_current();obs.append(z);emit(dict(stage='event_observation',source=r['source'],source_sha=r['raw_sha'],receipt_sha=z.receipt_sha,receipt=z.actual_receipt,protected=z.protected_receipt))
   emit(dict(stage='event_observation_gate',actual_qualified=len(obs),actual_full_typed=sum(x.protected_receipt['overall']for x in obs),source_physical_ticks=sum(x.actual_receipt['end_tick']-x.actual_receipt['start_tick']for x in obs),required=12))
   if len(obs)!=12:terminal('ABSTAIN_EVENT_SOURCE_EVIDENCE');return
   image=EventBankBeforeImage(ro);ledger=EventLedger();summary={}
   def restore():image.restore();require(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick and sha(PACKET.read_bytes())==side,'exact pristine owner/W/tick/source packet restored')
   try:
    for i,z in enumerate(obs,1):guard();admit_actual(ro,z,ledger,emit,i)
    owner=nr.digest(core);ledsha=ledger.sha();require(nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick and all(ro.episode_trace_status(i)=='missing'for i in range(len(ro.w_ca3_attractors))),'actual source-only writer no W or trace or clock');emit(dict(stage='memory_admission_terminal',owner=owner,W=w,tick=tick,ledger=ledsha,ledger_rows={str(k):sorted(v)for k,v in ledger.rows.items()},writes=len(obs),actual_rows=len(ro.w_ca3_attractors),language_unchanged={k:digest(getattr(ro,k))for k in LANGUAGE_FIELDS}))
    # All arms share exactly ONE acquired owner and exactly same memory update dose.
    # First fixed source group cohort; no adaptive angle or result choice.
    combined={k:{}for k in ('source_qualified','order_sham')};combined_scope={k:{}for k in combined};combined_routes=[]
    def run_phase(tag,rr):
     panels={};scopes={};routes={}
     for mode in MODES:
      guard();require(nr.digest(core)==owner and ledger.sha()==ledsha,'exact common observed source owner');pp,ss=panel(tag+'_'+mode,rr,mode,ledger);panels[mode]=pp;scopes[mode]=ss;routes[mode]=[]
      if mode!='order_sham':
       for r in rr:
        v=route_observation(r,ss[r['source_id']],pp[r['source_id']],owner,w)
        if v is not None and pp[r['source_id']]['ledger_route']['qualified']:routes[mode].append(v)
      emit(dict(stage='mode_terminal',phase=tag,mode=mode,actual_panels=len(pp),qualified_routes=len(routes[mode]),ledger_qualified=sum(x['ledger_route']['qualified']for x in pp.values()),owner=owner,ledger=ledsha))
     for m in combined:combined[m].update(panels[m]);combined_scope[m].update(scopes[m])
     combined_routes.extend(routes['source_qualified'])
     pairs=paired_physical_audit(packet['certificate'],routes['source_qualified'],panels['source_qualified'],scopes['source_qualified'],panels['order_sham'],scopes['order_sham']);summary[tag]=dict(qualified_by_mode={k:len(v)for k,v in routes.items()},counts={k:len(v)for k,v in panels.items()},coverage=coverage(pairs),pairs=pairs);emit(dict(stage='phase_terminal',phase=tag,**summary[tag]));return pairs
    pairs=run_phase('base',witness);groups={r['group']for r in pairs if r['qualified']and r['axis']=='chronology'};expand=len(groups)>=2;emit(dict(stage='expansion_gate',qualified_groups=sorted(groups),expand=expand));
    if expand:
     run_phase('paraphrase_query',extra)
     cross=paired_physical_audit(packet['certificate'],combined_routes,combined['source_qualified'],combined_scope['source_qualified'],combined['order_sham'],combined_scope['order_sham']);summary['combined']=dict(coverage=coverage(cross),pairs=cross);emit(dict(stage='combined_phase_terminal',**summary['combined']))
   finally:restore();emit(dict(stage='pristine_restored',owner=pin,W=w,tick=tick,sidecar=side))
   terminal('COMPLETE_SOURCE_QUALIFIED_DEDUP_DIAGNOSTIC',memory_writer_updates=12,actual_event_observation_ticks=24,summary=summary)
 finally:core.close()
if __name__=='__main__':main()
