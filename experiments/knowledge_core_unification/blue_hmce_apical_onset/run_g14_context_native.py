#!/usr/bin/env python3
"""Prospective G14 actual native source-specific onset context amplitude, no direct logits."""
from __future__ import annotations
import argparse,contextlib,hashlib,inspect,json,random,resource,time
from pathlib import Path
import numpy as np
import torch
import run_native as rn
from source_panel import Source
from relation_gate import Gate
import crossed_panel as cross
import run_v4_gate as g2
from run_provenance_native_v2 import WitnessDiagnostics,passive
from onset_source import source_key,live_authority,source_cue,replay_step,ReplayBeforeImage,DoseRefused,OnsetScope,receipt,digest,require,sha
from onset_context_amplitude import CAP,MODES,MagnitudeGate,ContextTransportScope
SEED=3641;EOS=50256
ARMS=('no_replay_typed',*MODES)
def source_design():
 out=[]
 for group in range(6):
  part=('fit','cal','held')[group//2]
  for query in (0,1):
   par=f'{group//2}-{query}'
   for split,tmp in (('train',0),('heldout',1)):
    # Fresh raw Dawn vs G10b Night, new facts and template; homonym within family.
    bits=(group//2%2,tmp,0,query,0,group//2%2,0);spec=cross.source(group,bits,'B');s=Source(spec.source_id,0,spec.raw,split,'B',spec.template);out.append((s,spec,par,group,part,query))
 require(len(out)==24 and len({s.raw for s,*_ in out})==24,'fresh24 source rows');return out

def inventory(core):
 ss=[];rows=[]
 for s,spec,pair,group,part,query in source_design():
  k=source_key(s);teacher=cross.required_response(s.raw);require(teacher.encode()not in s.raw,'hidden native teacher absent source');ids=tuple(core.encode_text(s.prompt));t=tuple(core.encode_text(teacher));require(len(t)==1 and core.decode_tokens(list(t)).strip()==teacher and EOS not in ids and EOS not in t,'native single content BPE')
  ss.append(s);rows.append(dict(key=s.source_id,prompt=s.prompt,prompt_ids=ids,response=teacher,response_ids=t,split=s.split,phase='B',template=s.template,raw_sha=s.digest,pair=pair,group=group,partition=part,query=query,source_key=repr(k)))
 train=[r for r in rows if r['split']=='train'];held=[r for r in rows if r['split']=='heldout'];require(len(train)==len(held)==12 and len({r['prompt_ids']for r in rows})==24 and len({r['source_key']for r in train})==12 and len({r['response_ids']for r in train})==12,'distinct literal BPE/source relations/native content target inventory')
 for r in held:require(sum(x['source_key']==r['source_key']and x['pair']==r['pair']for x in train)==1,'held paraphrase same native relation')
 return ss,rows,train

def acquired(core,gate,ss,train,emit):
 ro=core.dendritic_plateau_readout;lookup={s.source_id:s for s in ss};mapping={};actual=[];require(len(gate.rows)==len(ro.w_ca3_attractors)==12,'actual12 distinct acquired CA3 rows')
 for r in train:
  s=lookup[r['key']];k=source_key(s);eligible=[i for i,z in enumerate(gate.rows)if z=={k}];require(len(eligible)==1,'one unique acquired source row');row=eligible[0];kk,trace,base=live_authority(ro,gate,s,row);require(kk==k and row not in mapping,'actual unique native source row trace');mapping[row]=s;actual.append(dict(row=row,source=s.source_id,source_key=repr(k),trace_status=ro.episode_trace_status(row),trace=list(trace),trace_tensor=receipt(ro.w_episode_trace[row]),trace_len=int(ro.w_episode_trace_len[row]),pole=receipt(base)))
 require(set(mapping)==set(range(12)),'exact actual row inventory');emit(dict(stage='acquired_rows',rows=actual,active_tokens=list(ro.col_to_tok),SWR_sha=digest(ro.w_swr_dend_out),SWR_active=receipt(ro.w_swr_dend_out[:,:len(ro.col_to_tok)]),SWR_inactive_sha=digest(ro.w_swr_dend_out[:,len(ro.col_to_tok):]),base_W_sha=digest(ro.w_dend_out),core_W_sha=digest(ro.w_core_dend_out),shield_sha=digest(ro.shield.u_slow)));return mapping

def donor_inventory(core,gate,mapping,rows,nr,emit):
 # Native score computation only from already acquired actual source/row cues.
 # No physical teacher/output target fields read; CAL source partitions separate.
 pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);side=gate.row_digest();ro=core.dendritic_plateau_readout;by={r['key']:r for r in rows if r['split']=='train'};out={}
 with nr.ExternalEvaluationBackupCache()as cache,core.evaluation_context(external_backup_cache=cache):
  for row,s in mapping.items():
   k,_,base=live_authority(ro,gate,s,row);q=source_cue(s.raw,base,'typed');d=ro.apical_episode_code(q);score=ro.apical_logits(d,gate=float(ro.apical_replay_gain));require(score is not None and score.numel()==len(ro.col_to_tok),'actual native active scores');ctx=core._language_score_context(ro.col_to_tok,score,q);r=by[s.source_id];entry=dict(source=s.source_id,key=repr(k),row=row,partition=r['partition'],group=r['group'],query=r['query'],pair=r['pair'],scores=score.detach().clone(),context=ctx.detach().clone());out[repr(k)]=entry;emit(dict(stage='score_inventory',**{i:j for i,j in entry.items()if i not in ('scores','context')},scores=receipt(score),context=receipt(ctx),cue=receipt(q),code=receipt(d),gate=float(ro.apical_replay_gain),target_input=False))
 require(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick and gate.row_digest()==side,'score-only inventory exact owner restore')
 fit=[r for r in out.values()if r['partition']=='fit'];cal=[r for r in out.values()if r['partition']=='cal'];confidence=MagnitudeGate(fit,cal);emit(dict(stage='confidence_frozen',**confidence.summary))
 donors={}
 for k,r in out.items():
  z=[v for j,v in out.items()if j!=k and v['pair']==r['pair']and v['query']==r['query']and v['partition']==r['partition']and v['group']!=r['group']];require(len(z)==1,'source-only opposite-ref donor');donors[k]=z[0]
 emit(dict(stage='donor_map',rows={k:v['key']for k,v in donors.items()},selection='opposite source ref family, same literal query and partition, no target selection'));return out,confidence,donors

def panel(core,rows,ids,nr,observe,GenerationCase,score_raw,arm,gate,ss,emit,guard,conf=None,donors=None,scoreinv=None):
 out={};pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);side=gate.row_digest();lookup={s.source_id:s for s in ss};mode='stock_normalized'if arm=='no_replay_typed'else arm
 with nr.ExternalEvaluationBackupCache()as cache:
  for r in rows:
   guard();want=list(r['response_ids'])+[EOS];ref=GenerationCase(r['key'],r['pair'],r['prompt'],(r['response'],));ev=[];ap=[];on=[];gx=[];s=lookup[r['key']];k=r['source_key'];donor=donors[k]if arm=='residual_deranged'else None
   def g(z):ev.append(z);emit(z)
   with core.evaluation_context(external_backup_cache=cache):
    with contextlib.ExitStack()as stack:
     stack.enter_context(gate.scope());stack.enter_context(g2.source_scope(core,ss,gate,g,False));prov=WitnessDiagnostics(core,r['raw_sha'],ap.append,enable_apical=True);stack.enter_context(prov.scope());stack.enter_context(passive(core,ap.append));onset=stack.enter_context(OnsetScope(core,gate,prov,s,'typed',on.append).scope());stack.enter_context(ContextTransportScope(core,gate,prov,onset,s,mode,conf,donor,gx.append).scope());events=stack.enter_context(rn.cap.observe_source(core,'stock'));ranks,receipts=stack.enter_context(observe(core,want,ids,1));gen=core.pure_neural_generate_response(r['prompt'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
    end=int(core.chemistry.tick);check=nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=tick,end_tick=end,max_tokens=2,recovery=1,release=True);raw=score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-tick,max_tokens=2,expected_vocab_count=50257);raw.update(check)
   require(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick and gate.row_digest()==side,'exact common arm acquired owner/W/clock/sidecar restoration')
   phys=[e for e in events if e['stage']=='physical'];require([e['tick']for e in phys]==list(range(tick+1,end+1)),'actual native physical capture')
   q=[v for v in gx if v['stage']=='g14_context_return'];native=[v for v in gx if v['stage']=='g14_actual_native_onset'];fused=[v for v in gx if v['stage']=='g14_fused_transport'];require(len(q)==len(native)==len(fused) or not q,'actual G14 context/fused/read chain')
   if q:
    require(len(q)==1 and q[0]['returned_context']['sha256']==native[0]['returned_context_sha']and fused[0]['actual_fused_input']['sha256']==native[0]['fused']['input_sha']and fused[0]['actual_transmitted']['sha256']==native[0]['fused']['output_sha'],'exact native G14 score-context fused receipts')
    if scoreinv is not None:require(q[0]['actual_scores']['sha256']==digest(scoreinv[k]['scores'].detach().float()),'actual native onset score unchanged from frozen current SWR inventory')
    dc=[x for x in events if x['stage']=='decoder_component'and x['pos']==0];require(dc and dc[0]['presented']['sha256']==native[0]['presented']['sha256'],'actual native decoder component consumed fused context')
   exact=raw['decision_ids']==want and raw['learned_eos']and raw['eventless_decisions']==0 and raw['observed_output'].strip()==r['response'];row=dict(stage='panel',arm=arm,key=r['key'],pair=r['pair'],split=r['split'],partition=r['partition'],group=r['group'],expected=want,exact=exact,actual=raw,ranks=ranks,receipts=receipts,events=events,source=ev,apical=ap,onset=on,transport=gx,owner_after=pin,W_after=w,sidecar_after=side);emit(row);out[r['key']]=row
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();root=Path(__file__).resolve().parents[3];pins=json.loads(Path(__file__).with_name('G14_SOURCE_PINS.json').read_text());require(all(sha((root/k).read_bytes())==v for k,v in pins['blue'].items())and all(sha((a.repo/k).read_bytes())==v for k,v in pins['runtime'].items()),'frozen actual native source/helpers')
 torch0,Flat,Pair,GenerationCase,score_raw,nr,observe=rn.ar.source(a.repo.resolve(),a.assets.resolve());require(torch0 is torch,'exact native torch');require(list(inspect.signature(rn.ar.train).parameters)==['core','TokenizedDialogPair','rows','wave','scope','emit','guard'],'pinned actual training ABI');torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);start=time.monotonic()
 def guard():require(time.monotonic()-start<2700 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded disposable native read owner')
 core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids);ss,rows,train=inventory(core);prior=nr.digest(core);priorW=nr.data_sha256(core.spiking_language_loop.w_projector)
  with a.out.open('x')as file:
   def emit(r):file.write(json.dumps(r,separators=(',',':'),allow_nan=False,sort_keys=True)+'\n');file.flush()
   gate=Gate(core,ss,'keyed',emit,key_fn=source_key,parse_fn=cross.parse);emit(dict(stage='start',seed=SEED,runtime=rn.ar.RUNTIME,cases=rows,pins=pins,arms=ARMS,owner=prior,W=priorW,cap=CAP,replay_dose=.01));schedule=[]
   for wave in (1,2,3):
    seq=[train[(i*5+wave)%12]for j in range(4)for i in range(12)];scope=rn.ar.PositionScope(core.spiking_language_loop,'stock_observe')
    with gate.scope([r['key']for r in seq]),g2.source_scope(core,ss,gate,emit,True),rn.a2917.observe_training(core,Flat,'stock',seq,wave,emit,nr,guard):t=rn.ar.train(core,Pair,seq,wave,scope,emit,guard)
    require(t['physical_ticks']==480 and len(gate.writes)==len(gate.traces)==48,'actual native48 lessons/ticks/trace');require(all(gate.writes[i]['source']==seq[i]['key']and gate.writes[i]['row']==gate.traces[i]for i in range(48)),'actual registered replay schedule');schedule.extend((x['source'],x['row'])for x in gate.writes)
   pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);side=gate.row_digest();ro=core.dendritic_plateau_readout;emit(dict(stage='trained',owner=pin,W=w,tick=tick,sidecar=side,rows=len(gate.rows),actual_trace_status=[ro.episode_trace_status(i)for i in range(len(gate.rows))]));require(tick==1440,'actual144 lesson physical tick')
   try:mapping=acquired(core,gate,ss,train,emit)
   except RuntimeError as err:emit(dict(stage='terminal',status='ABSTAIN_AUTHORITY',reason=str(err),owner=pin,W=w,train_ticks=tick,release_permitted=False));return
   require(len(schedule)==144 and all(mapping[row].source_id==k for k,row in schedule),'exact actual replay source-row exposures');image=ReplayBeforeImage(ro);baseline=digest(ro.w_swr_dend_out);shield=digest(ro.shield.u_slow)
   def restore():
    image.restore();require(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick and gate.row_digest()==side and digest(ro.w_swr_dend_out)==baseline and digest(ro.shield.u_slow)==shield,'exact acquired owner and source sidecar restore')
   try:
    base=panel(core,rows,ids,nr,observe,GenerationCase,score_raw,'no_replay_typed',gate,ss,emit,guard);emit(dict(stage='arm_terminal',arm='no_replay_typed',owner=pin,W=w,tick=tick,exact=sum(z['exact']for z in base.values())))
    try:
     doses=[]
     for i,(k,row) in enumerate(schedule,1):guard();doses.append(replay_step(ro,gate,mapping[row],row,'typed',lambda r:emit(dict(r,arm='common_typed_replay')),i))
    except DoseRefused as err:emit(dict(stage='terminal_pending',status='ABSTAIN_DOSE',reason=str(err),partial_updates=len(doses)));restore();emit(dict(stage='terminal',status='ABSTAIN_DOSE',owner=pin,W=w,train_ticks=tick,release_permitted=False));return
    replay_owner=nr.digest(core);replay_swr=digest(ro.w_swr_dend_out);emit(dict(stage='common_replay_terminal',owner=replay_owner,W=w,tick=tick,sidecar=side,SWR_sha=replay_swr,updates=len(doses),dose_sum=sum(doses)));require(len(doses)==144 and core.chemistry.tick==tick and nr.data_sha256(core.spiking_language_loop.w_projector)==w and gate.row_digest()==side,'actual common replay owner exact')
    try:scoreinv,confidence,donors=donor_inventory(core,gate,mapping,rows,nr,emit)
    except RuntimeError as err:restore();emit(dict(stage='terminal',status='ABSTAIN_CAL',reason=str(err),owner=pin,W=w,train_ticks=tick,release_permitted=False));return
    for arm in MODES:
     guard();require(nr.digest(core)==replay_owner and digest(ro.w_swr_dend_out)==replay_swr,'same common replayed arm before');out=panel(core,rows,ids,nr,observe,GenerationCase,score_raw,arm,gate,ss,emit,guard,confidence,donors,scoreinv);require(nr.digest(core)==replay_owner and digest(ro.w_swr_dend_out)==replay_swr,'same common replayed arm after');emit(dict(stage='arm_terminal',arm=arm,owner=replay_owner,W=w,tick=tick,exact=sum(z['exact']for z in out.values())))
    restore();emit(dict(stage='terminal',status='COMPLETE',owner=pin,W=w,train_ticks=tick,wall=time.monotonic()-start,release_permitted=False))
   finally:restore()
 finally:core.close()
if __name__=='__main__':main()
