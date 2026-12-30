#!/usr/bin/env python3
"""G13e additive mechanical v2 native source witness and pre-prediction guard."""
from __future__ import annotations
import argparse,contextlib,json,random,resource,time,sys
from pathlib import Path
import numpy as np,torch
import run_native as rn
from source_protocol_common import canonical,sha,require
from chronology_native_bridge import tensor,digest,hook
from run_g13_chronology_native import PACKET,source_inventory,signature
from run_g13d_native import observe_event_mode,actual_route
from event_only_admission import inventory,admit_actual,EventLedger,ledger_route_join,MEMORY_FIELDS,LANGUAGE_FIELDS,decode_tensor
from ziwago.organism.trainer_handoff import data_sha256
from source_qualified_dedup_v2 import G13cV2Scope,v2_source_receipt
from chronology_typed_filter import EventClauseFilterScope
from chronology_spiking_acquisition import INPUT_MODE,SEED,TEACHER_ARMS,RouteRefused,verify_authority_choice,source_design,visible_teacher,teacher_schedule,source_fingerprint,assert_source_authority,compile_spiking_train,prep_options_scope,teacher_route_guard
from chronology_spiking_acquisition_v2 import ActualTeacherSourceScope,PrePredictionScope,prediction_quiescent
EOS=50256

def cases(core,rows):
 out={};offline={r['source_id']:r for r in json.loads(Path(__file__).with_name('R10_VISIBLE_TEACHER_SEPARATE.json').read_text())['rows']};require(len(offline)==48,'exact offline visible source teacher inventory')
 for r in rows:
  teacher=visible_teacher(r);t=list(core.encode_text(teacher));ids=list(core.encode_text(r['raw']));require(len(t)==1 and core.decode_tokens(t).strip()==teacher and teacher.encode()in r['raw'].encode() and ids==r['bpe']['ids']and core.decode_tokens(ids).strip()==r['raw'] and EOS not in t and offline[r['source_id']]['visible_label']==teacher and offline[r['source_id']]['expected_bpe']==t,'actual visible source single BPE teacher + exact native literal source decode');out[r['source_id']]=dict(key=r['source_id'],prompt=r['raw'],prompt_ids=ids,response=teacher,response_ids=t,split=r['split'],group=r['group'],bits=r['bits'])
 return out

def committed_first_read(panel):
 ranks=[x for x in panel['ranks']if x['position']==0 and x['prefix']==[]];
 if len(ranks)!=1 or not ranks[0]['eventful']:return None
 want=ranks[0]['feature_sha256'];c=[x for x in panel['events']if x['stage']=='decoder_component'and x['pos']==0 and x['prefix']==[]and data_sha256(decode_tensor(x['read']))==want]
 return dict(feature_sha=want,read_sha=c[-1]['read']['sha256'],matching_windows=len(c))if c else None

def expression_summary(baseline,rows):
 out={}
 for part in ('train_direct','held_template','held_ref','held_ref_template','held_all','all'):
  def selected(r):
   g,t=r['group'],r['bits'][1];return part=='all'or(part=='train_direct'and g<4 and t==0)or(part=='held_template'and g<4 and t==1)or(part=='held_ref'and g>=4 and t==0)or(part=='held_ref_template'and g>=4 and t==1)or(part=='held_all'and(g>=4 or t==1))
  z=[r for r in rows.values()if selected(r)];out[part]=dict(n=len(z),exact=sum(r['exact']for r in z),baseline_exact=sum(baseline[r['key']]['exact']for r in z),old_retained=sum(baseline[r['key']]['exact']and r['exact']for r in z),old_lost=sum(baseline[r['key']]['exact']and not r['exact']for r in z),new_exact=sum(not baseline[r['key']]['exact']and r['exact']for r in z),first_correct=sum(bool(r['ranks']and r['ranks'][0]['eventful']and r['ranks'][0]['winner']==r['expected'][0])for r in z),qualified_routes=sum(r['qualified_route']for r in z),qualified_physical_authority=sum(r['qualified_physical_authority']for r in z),committed_read_join=sum(r['committed_first_read']is not None for r in z));g={}
  for r in z:g.setdefault((r['group'],r['bits'][1]),[]).append(r)
  out[part]['both_ab_ba_exact_pairs']=sum(len(pair)==2 and all(r['exact']for r in pair)for pair in g.values());out[part]['eligible_ab_ba_pairs']=sum(len(pair)==2 for pair in g.values())
 return out

def marker_pair_audit(base,last,sources):
 out=[]
 for k,a in base.items():
  x=sources[k];z=[(j,b)for j,b in last.items()if sources[j]['group']==x['group']and sources[j]['bits'][:2]==x['bits'][:2]];require(len(z)==1,'fixed same-event-order query marker pair');j,b=z[0];sa,sb=a['chronology'],b['chronology'];selected=lambda r:[x for x in r if x['stage']=='chronology_selected'];de=lambda r:[x for x in r if x['stage']=='chronology_decoder'];ap,bp=selected(sa),selected(sb);ad,bd=de(sa),de(sb);ar,br=committed_first_read(a),committed_first_read(b);prep=lambda r:[x for x in r['events']if x['stage']=='physical'and x['prep']];out.append(dict(left=k,right=j,group=x['group'],same_event_order=True,qualified_routes=bool(a['qualified_route']and b['qualified_route']),same_actual_selected_rows=bool(ap and bp and ap[0]['rows']==bp[0]['rows'] and [x['sha256']for x in ap[0]['selected']]==[x['sha256']for x in bp[0]['selected']]),same_native_decoder_sum=bool(ad and bd and ad[0]['native']['sha256']==bd[0]['native']['sha256']),actual_concepts_equal=[r['concepts']for r in a['prep_options']]==[r['concepts']for r in b['prep_options']],left_concepts=[r['concepts']for r in a['prep_options']],right_concepts=[r['concepts']for r in b['prep_options']],prep_inputs_equal=[z['input']['sha256']for z in prep(a)]==[z['input']['sha256']for z in prep(b)],prep_physical_equal=prep(a)==prep(b),committed_read_pair_available=bool(ar and br),first_read_equal=(ar['read_sha']==br['read_sha'])if ar and br else None,first_score_equal=(a['ranks'][0]['score_f32_sha256']==b['ranks'][0]['score_f32_sha256'])if ar and br else None,free_decisions_equal=a['actual']['decision_ids']==b['actual']['decision_ids'],raw_query_equal=next(x['vector']['sha256']for x in a['events']if x['stage']=='raw_query')==next(x['vector']['sha256']for x in b['events']if x['stage']=='raw_query')))
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();root=Path(__file__).resolve().parents[3];pins=json.loads(Path(__file__).with_name('G13E_V2_SOURCE_PINS.json').read_text());require(all(sha((root/k).read_bytes())==v for k,v in pins['blue'].items())and all(sha((a.repo/k).read_bytes())==v for k,v in pins['runtime'].items()),'exact frozen G13e source/runtime helpers');choice=verify_authority_choice(json.loads(Path(__file__).with_name('G13D_3663_AUDIT.json').read_text()));torch0,Flat,Pair,GenerationCase,score_raw,nr,observe=rn.ar.source(a.repo.resolve(),a.assets.resolve());require(torch0 is torch,'exact native runtime');spike_train,trainer_pin=compile_spiking_train(rn.ar.train);torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);start=time.monotonic()
 def guard():require(time.monotonic()-start<2700 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded disposable native read owner')
 core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids);require(not core.use_ngrams,'actual native ngram route disabled');packet=json.loads(PACKET.read_text());rows=source_inventory(core,packet);source_map,train,first,base,last=source_design(packet);cc=cases(core,rows);pre=json.loads(Path(__file__).with_name('G13E_SOURCE_PREFLIGHT.json').read_text());require(pre['seed']==SEED and pre['authority_choice']==choice and pre['train_sources']==[r['source_id']for r in train]and pre['first_sources']==[r['source_id']for r in first]and pre['base_sources']==[r['source_id']for r in base]and pre['last_sources']==[r['source_id']for r in last]and pre['teacher_schedule']==[[r['source_id']for r in teacher_schedule(train,w)]for w in range(1,7)]and pre['offline_source_count']==48 and all(r['source_sha']==source_map[r['source']]['raw_sha']and r['teacher_bpe_sha']==sha(canonical(cc[r['source']]['response_ids']).encode())for r in pre['source_teacher_receipts']),'actual native source and teacher inventory exact offline preregistration');events0=inventory(packet);side=sha(PACKET.read_bytes());pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);ro=core.dendritic_plateau_readout;require(tick==0,'fresh owner no native training')
  with a.out.open('x')as file:
   def emit(r):file.write(canonical(r)+'\n');file.flush()
   emit(dict(stage='start',seed=SEED,owner=pin,W=w,tick=tick,sidecar=side,pins=pins,runtime=rn.ar.RUNTIME,input_choice=choice,trainer_pin=trainer_pin,mechanical_v2='actual consumed Pair preselection BPE witness and before-prediction route guard',offline_preflight_sha=sha(Path(__file__).with_name('G13E_SOURCE_PREFLIGHT.json').read_bytes()),train_sources=[r['source_id']for r in train],first_sources=[r['source_id']for r in first],base_sources=[r['source_id']for r in base],last_sources=[r['source_id']for r in last],event_sources=events0,cases=list(cc.values()),actual_native_ca3_rows=len(ro.w_ca3_attractors),initial_memory={k:tensor(getattr(ro,k))for k in MEMORY_FIELDS},initial_language={k:digest(getattr(ro,k))for k in LANGUAGE_FIELDS},initial_source_fingerprint=source_fingerprint(ro,EventLedger()),arms=TEACHER_ARMS,scope='native spiking-only cortical/SLL teacher using actual observed event-only CA3 memory and physical order+native motor package; visible source label teacher only'))
   def terminal(status,**kw):emit(dict(stage='terminal',status=status,release_permitted=False,wall=time.monotonic()-start,**kw))
   if len(ro.w_ca3_attractors)!=0:terminal('ABSTAIN_NOT_PRISTINE_EMPTY',owner=pin,W=w,tick=tick);return
   obs=[]
   with nr.ExternalEvaluationBackupCache()as cache:
    for r in events0:
     guard();z,attempt=observe_event_mode(core,r,source_map[r['parent_source']],INPUT_MODE,nr,rn.cap,cache)
     if z is None:emit(dict(stage='event_observation_refused',source=r['source'],raw_sha=r['raw_sha'],attempt=attempt));continue
     z.validate_current();obs.append(z);emit(dict(stage='event_observation',source=r['source'],source_sha=r['raw_sha'],receipt_sha=z.receipt_sha,receipt=z.actual_receipt,protected=z.protected_receipt,filter=attempt['filter']))
   emit(dict(stage='event_observation_gate',qualified=len(obs),fully_typed=sum(x.protected_receipt['overall']for x in obs),required=12))
   if len(obs)!=12 or not all(x.protected_receipt['overall']for x in obs):terminal('ABSTAIN_SOURCE_EVIDENCE',owner=pin,W=w,tick=tick);return
   ledger=EventLedger()
   for i,z in enumerate(obs,1):guard();admit_actual(ro,z,ledger,emit,i)
   owner=nr.digest(core);mem=source_fingerprint(ro,ledger);emit(dict(stage='memory_admission_terminal',owner=owner,W=w,tick=tick,ledger=ledger.sha(),ledger_rows={str(k):sorted(v)for k,v in ledger.rows.items()},writes=len(obs),actual_rows=len(ro.w_ca3_attractors),language_unchanged={k:digest(getattr(ro,k))for k in LANGUAGE_FIELDS},source_fingerprint=mem));require(nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick,'source-only event memory no native language writer')
   if len(ro.w_ca3_attractors)!=12 or any(len(v)!=1 for v in ledger.rows.values()):terminal('ABSTAIN_SOURCE_MEMORY_AUTHORITY',owner=owner,W=w,tick=tick);return
   assert_source_authority(ro,ledger,mem)
   def panel(arm,cohort,dedup):
    p0=nr.digest(core);ww=nr.data_sha256(core.spiking_language_loop.w_projector);t0=int(core.chemistry.tick);out={}
    with nr.ExternalEvaluationBackupCache()as cache:
     for source in cohort:
      guard();assert_source_authority(core.dendritic_plateau_readout,ledger,mem);r=cc[source['source_id']];want=list(r['response_ids'])+[EOS];ref=GenerationCase(r['key'],str(r['group']),r['prompt'],(r['response'],));sc=[];fl=[];po=[]
      with core.evaluation_context(external_backup_cache=cache):
       with contextlib.ExitStack()as stack:
        events=stack.enter_context(rn.cap.observe_source(core,'stock'));stack.enter_context(EventClauseFilterScope(core,source,INPUT_MODE,fl.append).scope());stack.enter_context(prep_options_scope(core,po.append));stack.enter_context(G13cV2Scope(core,source,ledger,sc.append,dedup).scope());ranks,receipts=stack.enter_context(observe(core,want,ids,1));gen=core.pure_neural_generate_response(r['prompt'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
       end=int(core.chemistry.tick);check=nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=t0,end_tick=end,max_tokens=2,recovery=1,release=True);actual=score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-t0,max_tokens=2,expected_vocab_count=50257);actual.update(check)
      require(nr.digest(core)==p0 and nr.data_sha256(core.spiking_language_loop.w_projector)==ww and core.chemistry.tick==t0 and sha(PACKET.read_bytes())==side,'exact free panel acquired owner/W/tick/sidecar restoration');assert_source_authority(core.dendritic_plateau_readout,ledger,mem);phys=[e for e in events if e['stage']=='physical'];require([e['tick']for e in phys]==list(range(t0+1,end+1)),'actual native physical tick capture');exact=actual['decision_ids']==want and actual['learned_eos']and actual['eventless_decisions']==0 and actual['observed_output'].strip()==r['response'];z=dict(stage='panel',arm=arm,dedup_mode=dedup,key=r['key'],split=r['split'],group=r['group'],bits=r['bits'],expected=want,exact=exact,actual=actual,ranks=ranks,receipts=receipts,events=events,chronology=sc,filter=fl,prep_options=po,owner_after=p0,W_after=ww,sidecar_after=side,ledger_after=ledger.sha());z['parity_sha']=signature(z);z['ledger_route']=ledger_route_join(source,sc,z,ledger);o,rec=actual_route(source,sc,z,p0,ww);z['repeat_exact_bpe']=rec;z['committed_first_read']=committed_first_read(z);
      try:proof=teacher_route_guard(source,sc,events,ledger,dedup);z['read_route_proof']=proof
      except RouteRefused as err:z['read_route_proof']=dict(qualified=False,reason=str(err))
      z['qualified_physical_authority']=bool(z['read_route_proof']['qualified']and (z['ledger_route']or{}).get('qualified')and z['ledger_route'].get('typed_source_evidence')and z['committed_first_read'] is not None);z['qualified_route']=o is not None and z['ledger_route']['qualified']and bool(z['ledger_route'].get('typed_source_evidence'))and z['committed_first_read']is not None;emit(z);out[r['key']]=z
    return out
   baseline=panel('baseline_ordered',first,'source_qualified');direct={r['source_id']:baseline[r['source_id']]for r in base};querylast=panel('baseline_query_last',last,'source_qualified');emit(dict(stage='query_marker_read_only',pairs=marker_pair_audit(direct,querylast,source_map),scope='same event order, literal first/last marker; actual concepts, physical motor/read/full score; no mixed-query teacher'))
   if not all(r['qualified_route']for r in direct.values()):terminal('ABSTAIN_FRESH_TYPED_ROUTE',owner=owner,W=w,tick=tick);return
   snapshot=core.export_runtime_state();snapshot_sha=nr.data_sha256(snapshot);common_owner=nr.digest(core);prng=random.getstate();nrng=np.random.get_state();trng=torch.get_rng_state().clone();require(common_owner==owner,'source memory owner baseline restoration exact');emit(dict(stage='common_acquired_snapshot',owner=common_owner,W=w,tick=tick,snapshot_sha=snapshot_sha,source_fingerprint=mem))
   def restore():
    core.load_runtime_state(snapshot,remove_missing_attributes=True);random.setstate(prng);np.random.set_state(nrng);torch.set_rng_state(trng);require(nr.digest(core)==common_owner and nr.data_sha256(snapshot)==snapshot_sha and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick,'exact common acquired owner and RNG restore');assert_source_authority(core.dendritic_plateau_readout,ledger,mem)
   results={}
   for arm in TEACHER_ARMS:
    guard();restore();dedup='source_qualified'if arm=='ordered'else'order_sham'if arm=='reverse'else'stock';count=0;rows_out=[];refused=None;emit(dict(stage='arm_start',arm=arm,owner=common_owner,W=w,tick=tick,source_fingerprint=mem))
    try:
     for wave in range(1,7):
      for source in teacher_schedule(train,wave):
       guard();assert_source_authority(core.dendritic_plateau_readout,ledger,mem);r=cc[source['source_id']];lesson=count+1;t0=int(core.chemistry.tick);w0=nr.data_sha256(core.spiking_language_loop.w_projector);fl=[];sc=[];po=[];writer_guards=[];prelog=[];local=[];events=[];loop=core.spiking_language_loop;old_learn=loop.learn;pair_scope=None;pre_guard=None
       def watched(z):local.append(z);emit(dict(z,arm=arm,lesson=lesson))
       def guarded_learn(out,target,*a,**kw):
        try:assert_source_authority(core.dendritic_plateau_readout,ledger,mem)
        except RuntimeError as err:raise RouteRefused('actual source memory authority changed before local native writer: '+str(err))
        proof=teacher_route_guard(source,sc,events,ledger,dedup,po);
        if pre_guard is None or len(pre_guard.guards)!=len(writer_guards)+1 or pre_guard.guards[-1]['route']!=proof:raise RouteRefused('actual preceding pre-prediction proof unavailable or changed before actual native writer')
        if pair_scope is None or not pair_scope.active or pair_scope.pair is None or pair_scope.pair.stimulus_ids is not pair_scope.ids_ref or list(pair_scope.ids_ref)!=source['bpe']['ids'] or pair_scope.pair.source_dataset!=pair_scope.receipt['actual_pair_source_dataset']:raise RouteRefused('actual consumed Pair source changed before actual native writer')
        pos=len(writer_guards);actual_component=[x for x in events if x['stage']=='decoder_component'and x['pos']==pos];
        if len(actual_component)!=1 or actual_component[0]['q']!=pre_guard.guards[-1]['actual_teacher_q']:raise RouteRefused('actual native teacher component q does not match preceding guarded native decoder input')
        require(proof['qualified'],'actual teacher source route before native writer');writer_guards.append(proof);z=old_learn(out,target,*a,**kw);qok,qreason=prediction_quiescent(loop,'G13e v2 after actual native writer');
        if not qok:raise RouteRefused(qreason)
        try:assert_source_authority(core.dendritic_plateau_readout,ledger,mem)
        except RuntimeError as err:raise RouteRefused('actual source memory authority changed during local native writer: '+str(err))
        return z
       try:
        with contextlib.ExitStack()as stack:
         events=stack.enter_context(rn.cap.observe_source(core,'stock'));stack.enter_context(EventClauseFilterScope(core,source,INPUT_MODE,fl.append).scope());stack.enter_context(prep_options_scope(core,po.append));stack.enter_context(G13cV2Scope(core,source,ledger,sc.append,dedup).scope());pair_scope=ActualTeacherSourceScope(core,source,prelog.append);stack.enter_context(pair_scope.scope());pre_guard=PrePredictionScope(core,source,ledger,mem,sc,events,po,dedup,pair_scope,prelog.append);stack.enter_context(pre_guard.scope());stack.enter_context(hook(loop,'learn',guarded_learn));scope=rn.ar.PositionScope(loop,'stock_observe');t=spike_train(core,Pair,[r],wave,scope,watched,guard)
       except RouteRefused as err:
        refused=str(err);emit(dict(stage='lesson_refused',arm=arm,lesson=lesson,key=r['key'],reason=refused,actual_filter=fl,chronology=sc,prep_options=po,events=events,writer_guards=writer_guards,actual_pair_source=None if pair_scope is None else pair_scope.receipt,pre_prediction_guards=[]if pre_guard is None else pre_guard.guards,v2_source_log=prelog,pending_credit_quiescent=prediction_quiescent(loop,'G13e v2 affected arm refusal')[0],partial_writer_receipts=local,actual_ticks=int(core.chemistry.tick)-t0,W_before=w0,W_after=nr.data_sha256(core.spiking_language_loop.w_projector)));break
       try:assert_source_authority(core.dendritic_plateau_readout,ledger,mem)
       except RuntimeError as err:refused=str(err);emit(dict(stage='lesson_refused',arm=arm,lesson=lesson,key=r['key'],reason=refused,actual_filter=fl,chronology=sc,prep_options=po,events=events,writer_guards=writer_guards,actual_pair_source=None if pair_scope is None else pair_scope.receipt,pre_prediction_guards=[]if pre_guard is None else pre_guard.guards,v2_source_log=prelog,pending_credit_quiescent=prediction_quiescent(loop,'G13e v2 affected arm refusal')[0],partial_writer_receipts=local,actual_ticks=int(core.chemistry.tick)-t0,W_before=w0,W_after=nr.data_sha256(core.spiking_language_loop.w_projector)));break
       require(t['native']['dendritic']==t['native']['hippocampal']==0 and len(writer_guards)==2 and len(scope.rows)==2 and len(pre_guard.guards)==2 and pair_scope.receipt is not None and pair_scope.count==1 and prediction_quiescent(loop,'G13e v2 completed lesson')[0],'actual spiking-only local native teacher credit and two source route guards');count+=1;phys=[e for e in events if e['stage']=='physical'];require([x['tick']for x in phys]==list(range(t0+1,int(core.chemistry.tick)+1)),'actual native physical lesson ticks');z=dict(stage='lesson_complete',arm=arm,lesson=count,wave=wave,key=r['key'],dedup_mode=dedup,filter_mode=INPUT_MODE,actual_filter=fl,chronology=sc,prep_options=po,events=events,guards=writer_guards,actual_pair_source=pair_scope.receipt,pre_prediction_guards=pre_guard.guards,v2_source_log=prelog,pending_credit_quiescent=True,writer_receipts=scope.rows,actual_ticks=int(core.chemistry.tick)-t0,W_before=w0,W_after=nr.data_sha256(core.spiking_language_loop.w_projector),source_fingerprint=mem,native=t['native']);emit(z);rows_out.append(z)
      if refused:break
     if refused:results[arm]=dict(status='ABSTAIN_SOURCE_AUTHORITY',lessons=count,reason=refused);emit(dict(stage='arm_terminal',arm=arm,**results[arm]));continue
     require(count==48,'complete prereg native teacher schedule');post=nr.digest(core);postW=nr.data_sha256(core.spiking_language_loop.w_projector);posttick=int(core.chemistry.tick);natural=panel(arm+'_natural',first,'source_qualified');alt=panel(arm+'_reverse_view',base,'order_sham')if arm!='stock'else panel(arm+'_stock_view',first,'stock');require(nr.digest(core)==post and nr.data_sha256(core.spiking_language_loop.w_projector)==postW and core.chemistry.tick==posttick,'exact trained owner read-only evaluation');results[arm]=dict(status='COMPLETE',lessons=count,train_ticks=posttick-tick,owner=post,W=postW,natural_exact=sum(r['exact']for r in natural.values()),alternate_exact=sum(r['exact']for r in alt.values()),natural_expression=expression_summary(baseline,natural),alternate_expression=expression_summary(baseline,alt));emit(dict(stage='arm_terminal',arm=arm,**results[arm]))
    finally:
     ok,reason=prediction_quiescent(core.spiking_language_loop,'G13e v2 safe acquired-owner restore')
     if not ok:
      # Native credit is not serialized: do not consume it with a fake teacher or clear it.
      exc=sys.exc_info()[1];emit(dict(stage='owner_quarantined',arm=arm,reason=reason,unexpected_error=None if exc is None else repr(exc),W=nr.data_sha256(core.spiking_language_loop.w_projector),tick=int(core.chemistry.tick),source_fingerprint=source_fingerprint(core.dendritic_plateau_readout,ledger),owner_restored=False));terminal('ABSTAIN_NATIVE_PENDING_CREDIT_QUARANTINE',owner_restored=False,W=nr.data_sha256(core.spiking_language_loop.w_projector),tick=int(core.chemistry.tick),summary=results);return
     restore();emit(dict(stage='arm_restored',arm=arm,owner=common_owner,W=w,tick=tick,source_fingerprint=mem))
   terminal('COMPLETE_CHRONOLOGICAL_SPIKING_ABLATION',owner=common_owner,W=w,tick=tick,source_fingerprint=mem,summary=results)
 finally:core.close()
if __name__=='__main__':main()
