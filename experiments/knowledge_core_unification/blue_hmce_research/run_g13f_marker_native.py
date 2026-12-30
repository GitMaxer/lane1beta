#!/usr/bin/env python3
"""Prospective G13f read-only native query-marker motor-cue test, no teaching."""
from __future__ import annotations
import argparse,contextlib,json,random,resource,time
from pathlib import Path
import numpy as np,torch
import run_native as rn
from source_protocol_common import canonical,sha,require
from chronology_native_bridge import tensor,digest
from run_g13_chronology_native import PACKET,source_inventory
from run_g13d_native import observe_event_mode
from event_only_admission import inventory,admit_actual,EventLedger,LANGUAGE_FIELDS
from source_qualified_dedup_v2 import G13cV2Scope,v2_source_receipt
from chronology_typed_filter import EventClauseFilterScope
from chronology_spiking_acquisition import source_design,source_fingerprint,assert_source_authority,verify_authority_choice,prep_options_scope
from run_g13e_native import committed_first_read
from query_marker_motor import MarkerCodebook,QueryMarkerMotorScope,MODES,ANGLE,marker_ids
SEED=3667
INPUT_MODE='full_descriptive'

def paired_inventory(packet):
 _,_,_,base,last=source_design(packet); pairs=[]
 for x in base:
  ys=[y for y in last if y['group']==x['group']and y['bits'][:2]==x['bits'][:2]];require(len(ys)==1,'fixed same-order literal first/last pair');y=ys[0]
  require(x['ordered_events']==y['ordered_events']and all(a['span']['literal']==b['span']['literal']for a,b in zip(x['events'],y['events'])),'same two event literal clauses/order');require(marker_ids(x)['marker']=='first'and marker_ids(y)['marker']=='last','literal opposite query marker');m=x['query']['marker'];raw=x['raw'].encode();require(raw[:m['start']]+b'last'+raw[m['end']:]==y['raw'].encode(),'only literal first/last query marker differs');pairs.append((x,y))
 require(len(pairs)==12 and len({r['source_id']for p in pairs for r in p})==24,'fixed 12 actual query pairs/24 distinct sources');return pairs

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();root=Path(__file__).resolve().parents[3];here=Path(__file__).parent
 pins=json.loads((here/'G13F_SOURCE_PINS.json').read_text());require(all(sha((root/k).read_bytes())==v for k,v in pins['blue'].items())and all(sha((a.repo/k).read_bytes())==v for k,v in pins['runtime'].items()),'exact frozen marker source/runtime pins')
 choice=verify_authority_choice(json.loads((here/'G13D_3663_AUDIT.json').read_text()));require(choice['input_mode']==INPUT_MODE,'exact prior full typed input authority')
 torch0,Flat,Pair,GenerationCase,score_raw,nr,observe=rn.ar.source(a.repo.resolve(),a.assets.resolve());require(torch0 is torch,'exact native runtime');torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);start=time.monotonic();require(rn.ar.available()>=3145728,'bounded owner start available memory')
 def guard():require(time.monotonic()-start<1800 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded disposable native read owner')
 core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids);require(not core.use_ngrams,'native ngram disabled');packet=json.loads(PACKET.read_text());rows=source_inventory(core,packet);source_map={r['source_id']:r for r in rows};pairs=paired_inventory(packet);offline=json.loads((here/'G13F_OFFLINE_PREFLIGHT.json').read_text());require(offline['seed']==SEED and offline['authority_choice']==choice and offline['pairs']==[[x['source_id'],y['source_id']]for x,y in pairs]and offline['targets_supplied']==0,'exact frozen marker pair offline preregistration');panel_rows=[r for p in pairs for r in p];events0=inventory(packet);side=sha(PACKET.read_bytes());pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);ro=core.dendritic_plateau_readout
  with a.out.open('x')as file:
   def emit(r):file.write(canonical(r)+'\n');file.flush()
   def finish(status,**kw):emit(dict(stage='terminal',status=status,seed=SEED,wall=time.monotonic()-start,source_train_ticks=0,release_permitted=False,**kw))
   emit(dict(stage='start',seed=SEED,owner=pin,W=w,tick=tick,sidecar=side,pins=pins,runtime=rn.ar.RUNTIME,input_choice=choice,angle=ANGLE,arms=MODES,pairs=[dict(group=x['group'],left=x['source_id'],right=y['source_id'],left_marker=marker_ids(x),right_marker=marker_ids(y))for x,y in pairs],event_sources=events0,actual_native_ca3_rows=len(ro.w_ca3_attractors),initial_language={k:digest(getattr(ro,k))for k in LANGUAGE_FIELDS},targets_supplied=0))
   if len(ro.w_ca3_attractors)!=0 or tick!=0:finish('ABSTAIN_NOT_PRISTINE_EMPTY');return
   obs=[]
   with nr.ExternalEvaluationBackupCache()as cache:
    for r in events0:
     guard();z,attempt=observe_event_mode(core,r,source_map[r['parent_source']],INPUT_MODE,nr,rn.cap,cache)
     if z is None:emit(dict(stage='event_observation_refused',source=r['source'],attempt=attempt));continue
     z.validate_current();obs.append(z);emit(dict(stage='event_observation',source=r['source'],receipt_sha=z.receipt_sha,receipt=z.actual_receipt,protected=z.protected_receipt,filter=attempt['filter']))
   if len(obs)!=12 or not all(z.protected_receipt['overall']for z in obs):finish('ABSTAIN_FULL_TYPED_SOURCE');return
   ledger=EventLedger()
   for i,z in enumerate(obs,1):guard();admit_actual(ro,z,ledger,emit,i)
   mem=source_fingerprint(ro,ledger);require(nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick,'source-only event memory no native language writer');assert_source_authority(ro,ledger,mem)
   # All three native sensory codes are pre-warmed once, equally available to every arm;
   # no extra physics, teacher, W write, or correct target. Snapshot only after codebook.
   book=MarkerCodebook.from_sources(core,panel_rows);owner=nr.digest(core);require(nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick,'code enrollment no physical/teacher W change');assert_source_authority(ro,ledger,mem)
   emit(dict(stage='common_observed_owner',owner=owner,W=w,tick=tick,source_fingerprint=mem,codebook_sha=book.pin,codes=[dict(literal=n,id=i,code=tensor(v),sha=h)for n,i,v,h in book.entries]))
   seen={};arms_done=0
   for mode in MODES:
    guard();require(nr.digest(core)==owner,'same exact common observed owner at arm start');seen[mode]={}
    with nr.ExternalEvaluationBackupCache()as cache:
     for source in panel_rows:
      guard();assert_source_authority(ro,ledger,mem);r=GenerationCase(source['source_id'],str(source['group']),source['raw'],('diagnostic-only',));chron=[];fl=[];po=[];motor=[]
      with core.evaluation_context(external_backup_cache=cache):
       with contextlib.ExitStack()as stack:
        events=stack.enter_context(rn.cap.observe_source(core,'stock'));stack.enter_context(EventClauseFilterScope(core,source,INPUT_MODE,fl.append).scope());stack.enter_context(prep_options_scope(core,po.append));cs=stack.enter_context(G13cV2Scope(core,source,ledger,chron.append,'source_qualified').scope());ms=stack.enter_context(QueryMarkerMotorScope(core,source,cs,book,mode,motor.append,read_only=True).scope());ranks,receipts=stack.enter_context(observe(core,[],ids,1));gen=core.pure_neural_generate_response(source['raw'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
       end=int(core.chemistry.tick);check=nr.verify_recovered_rollout(core,r,gen,receipts,start_tick=tick,end_tick=end,max_tokens=2,recovery=1,release=True);actual=score_raw(r,gen,eos_token_id=50256,physical_ticks=end-tick,max_tokens=2,expected_vocab_count=50257);actual.update(check)
      require(nr.digest(core)==owner and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick and sha(PACKET.read_bytes())==side,'exact restored observed owner/W/tick/sidecar');assert_source_authority(ro,ledger,mem)
      phys=[e for e in events if e['stage']=='physical'];prep=[e for e in phys if e['prep']];require([e['tick']for e in phys]==list(range(tick+1,end+1)),'complete actual native physical tick capture');mr=[z for z in motor if z['stage']=='G13F_motor_receipt'];forw=[z for z in motor if z['stage']=='G13F_actual_forwarded_step'];dec=[z for z in chron if z['stage']=='chronology_decoder'];qual=bool(ms.qualified and len(mr)==1 and len(forw)==len(prep)==3 and len(dec)==1 and all(all(e['input'][k]==s['forwarded'][k] for k in ('sha256','shape','dtype')) for e,s in zip(prep,forw)) and all(dec[0]['native'][k]==dec[0]['actual'][k] for k in ('sha256','shape','dtype')) and not dec[0]['modified'])
      z=dict(stage='panel',mode=mode,key=source['source_id'],group=source['group'],split=source['split'],bits=source['bits'],source_sha=source['raw_sha'],actual=actual,ranks=ranks,receipts=receipts,events=events,chronology=chron,filter=fl,prep_options=po,motor=motor,owner_after=owner,W_after=w,ledger_after=ledger.sha(),qualified_motor_physical_join=qual,targets_supplied=0);z['committed_first_read']=committed_first_read(z);emit(z);read=z['committed_first_read'];seen[mode][source['source_id']]=dict(qualified=qual,prep=[{k:e['input'][k]for k in ('sha256','shape','dtype')}for e in prep],decoder=({k:dec[0]['native'][k]for k in ('sha256','shape','dtype')}if len(dec)==1 else None),read=read['read_sha']if read else None,score=ranks[0]['score_f32_sha256']if read else None,decisions=actual['decision_ids'])
    arms_done+=1;emit(dict(stage='arm_terminal',mode=mode,panels=len(seen[mode]),owner=owner,W=w,tick=tick))
   out=[]
   for x,y in pairs:
    for mode in MODES:
     p,q=seen[mode][x['source_id']],seen[mode][y['source_id']];valid=bool(p['qualified']and q['qualified']);out.append(dict(mode=mode,group=x['group'],split=x['split'],left=x['source_id'],right=y['source_id'],qualified_pair=valid,same_source_pole_inputs=valid and p['prep'][:2]==q['prep'][:2],same_motor_input=valid and p['prep'][2]==q['prep'][2],same_decoder_sum=bool(p['decoder']and p['decoder']==q['decoder']),read_available=bool(p['read']and q['read']),same_read=(p['read']==q['read'])if p['read']and q['read']else None,same_first_score=(p['score']==q['score'])if p['score']and q['score']else None,same_decisions=p['decisions']==q['decisions']))
   finish('COMPLETE_READ_ONLY_MARKER_DIAGNOSTIC',panels=sum(len(v)for v in seen.values()),arms=arms_done,pairs=out,owner=owner,W=w,tick=tick,targets_supplied=0)
 finally:core.close()
if __name__=='__main__':main()
