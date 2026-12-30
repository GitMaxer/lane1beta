#!/usr/bin/env python3
"""Prospective G15b actual owner, centered native token-score contrast, no output edit."""
from __future__ import annotations
import argparse,contextlib,inspect,json,random,resource,time
from pathlib import Path
import numpy as np,torch
import run_native as rn
from source_panel import Source
from relation_gate import Gate
import crossed_panel as cross
import run_v4_gate as g2
from run_provenance_native_v2 import WitnessDiagnostics,passive
import run_g14_context_native as g14
from onset_source import source_key,live_authority,source_cue,replay_step,ReplayBeforeImage,DoseRefused,OnsetScope,receipt,digest,require,sha
from centered_apical_context import CAP,actual_contrast,ContrastGate,CenteredTransportScope
SEED=3661;EOS=50256
POLICIES=('small_cal','small_fixed','wave8_small')
MODES=('positive','centered','centered_deranged','centered_orthogonal')
ARMS=('no_replay_typed','stock_normalized','fallback',*(p+'_'+m for p in POLICIES for m in MODES))

def source_design():
 out=[]
 for group in range(6):
  part=('fit','cal','held')[group//2]
  for query in (0,1):
   par=f'{group//2}-{query}'
   for split,tmp in (('train',0),('heldout',1)):
    # Fresh literal combinations: Night, changed orientation, measured mass,
    # category complement and observed alias vs prior G10b/G14 raw cohorts.
    bits=(1-group//2%2,tmp,1,query,1,1-group//2%2,1);spec=cross.source(group,bits,'B');s=Source(spec.source_id,0,spec.raw,split,'B',spec.template);out.append((s,spec,par,group,part,query))
 require(len(out)==24 and len({s.raw for s,*_ in out})==24,'fresh24 source rows');return out

def inventory(core):
 old=g14.source_design;g14.source_design=source_design
 try:ss,rows,train=g14.inventory(core)
 finally:g14.source_design=old
 offline=json.loads(Path(__file__).with_name('G15B_NATIVE_SOURCE_INVENTORY.json').read_text());want={r['source']:r for r in offline['rows']};require(offline['seed']==SEED and len(want)==len(rows)==24,'exact offline source inventory');
 for r in rows:
  q=want[r['key']];require(r['prompt']==q['raw'] and r['raw_sha']==q['raw_sha'] and list(r['prompt_ids'])==q['expected_offline_bpe'] and all(r[k]==q[k]for k in ('source_key','split','pair','group','partition','query')),'actual native source BPE/partition exact offline receipt')
 return ss,rows,train

def pack(c):return {k:receipt(v)if isinstance(v,torch.Tensor)else v for k,v in c.items()}
def donor_inventory(core,gate,mapping,rows,nr,emit):
 pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);side=gate.row_digest();ro=core.dendritic_plateau_readout;by={r['key']:r for r in rows if r['split']=='train'};out={}
 with nr.ExternalEvaluationBackupCache()as cache,core.evaluation_context(external_backup_cache=cache):
  for row,s in mapping.items():
   k,_,base=live_authority(ro,gate,s,row);q=source_cue(s.raw,base,'typed');d=ro.apical_episode_code(q);score=ro.apical_logits(d,gate=float(ro.apical_replay_gain));require(score is not None and score.numel()==len(ro.col_to_tok),'actual active native scores');ctx=core._language_score_context(ro.col_to_tok,score,q);c=actual_contrast(core,ro.col_to_tok,score,q,ctx);r=by[s.source_id];entry=dict(source=s.source_id,key=repr(k),row=row,partition=r['partition'],group=r['group'],query=r['query'],pair=r['pair'],scores=score.detach().clone(),context=ctx.detach().clone(),contrast=c);out[repr(k)]=entry;emit(dict(stage='score_inventory',**{i:j for i,j in entry.items()if i not in ('scores','context','contrast')},score_ids=list(ro.col_to_tok),scores=receipt(score),context=receipt(ctx),contrast=pack(c),cue=receipt(q),code=receipt(d),gate=float(ro.apical_replay_gain),target_input=False))
 require(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick and gate.row_digest()==side,'score-only inventory exact owner restore')
 fit=[r for r in out.values()if r['partition']=='fit'];cal=[r for r in out.values()if r['partition']=='cal'];confidence=ContrastGate(fit,cal);emit(dict(stage='confidence_frozen',**confidence.summary));donors={}
 for k,r in out.items():
  z=[v for j,v in out.items()if j!=k and v['pair']==r['pair']and v['query']==r['query']and v['partition']==r['partition']and v['group']!=r['group']];require(len(z)==1,'source-only opposite-ref donor');donors[k]=z[0]
 emit(dict(stage='donor_map',rows={k:v['key']for k,v in donors.items()},selection='opposite source ref family, same literal query and partition, no target selection'));return out,confidence,donors

def panel(core,rows,ids,nr,observe,GenerationCase,score_raw,arm,gate,ss,emit,guard,conf,donors,scoreinv):
 out={};pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);side=gate.row_digest();lookup={s.source_id:s for s in ss};policy,mode=('small_cal','fallback')if arm=='fallback'else next((p,arm[len(p)+1:])for p in POLICIES if arm.startswith(p+'_'));require(mode=='fallback'or mode in MODES,'fixed prospective matched arms')
 with nr.ExternalEvaluationBackupCache()as cache:
  for r in rows:
   guard();want=list(r['response_ids'])+[EOS];ref=GenerationCase(r['key'],r['pair'],r['prompt'],(r['response'],));ev=[];ap=[];on=[];gx=[];s=lookup[r['key']];k=r['source_key'];donor=donors[k]if mode=='centered_deranged'else None
   def g(z):ev.append(z);emit(z)
   with core.evaluation_context(external_backup_cache=cache):
    with contextlib.ExitStack()as stack:
     stack.enter_context(gate.scope());stack.enter_context(g2.source_scope(core,ss,gate,g,False));prov=WitnessDiagnostics(core,r['raw_sha'],ap.append,enable_apical=True);stack.enter_context(prov.scope());stack.enter_context(passive(core,ap.append));onset=stack.enter_context(OnsetScope(core,gate,prov,s,'typed',on.append).scope());stack.enter_context(CenteredTransportScope(core,gate,prov,onset,s,mode,policy,conf,donor,gx.append).scope());events=stack.enter_context(rn.cap.observe_source(core,'stock'));ranks,receipts=stack.enter_context(observe(core,want,ids,1));gen=core.pure_neural_generate_response(r['prompt'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
    end=int(core.chemistry.tick);check=nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=tick,end_tick=end,max_tokens=2,recovery=1,release=True);raw=score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-tick,max_tokens=2,expected_vocab_count=50257);raw.update(check)
   require(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick and gate.row_digest()==side,'exact common arm acquired owner/W/clock/sidecar restoration');phys=[e for e in events if e['stage']=='physical'];require([e['tick']for e in phys]==list(range(tick+1,end+1)),'actual native physical capture')
   q=[v for v in gx if v['stage']=='g15b_context_return'];native=[v for v in gx if v['stage']=='g15b_actual_native_onset'];fused=[v for v in gx if v['stage']=='g15b_fused_transport'];require(len(q)==len(native)==len(fused)or not q,'actual G15b context/fused/read chain')
   if q:
    require(len(q)==1 and q[0]['returned_context']['sha256']==native[0]['returned_context_sha']and fused[0]['actual_fused_input']['sha256']==native[0]['fused']['input_sha']and fused[0]['actual_transmitted']['sha256']==native[0]['fused']['output_sha'],'exact native G15b score-context fused receipts');require(q[0]['actual_scores']['sha256']==digest(scoreinv[k]['scores'].detach().float())and q[0]['contrast']==pack(scoreinv[k]['contrast']),'exact actual native onset score/code inventory unchanged');dc=[x for x in events if x['stage']=='decoder_component'and x['pos']==0];require(dc and dc[0]['presented']['sha256']==native[0]['presented']['sha256'],'actual native decoder component consumed fused context')
   exact=raw['decision_ids']==want and raw['learned_eos']and raw['eventless_decisions']==0 and raw['observed_output'].strip()==r['response'];row=dict(stage='panel',arm=arm,key=r['key'],pair=r['pair'],split=r['split'],partition=r['partition'],group=r['group'],expected=want,exact=exact,actual=raw,ranks=ranks,receipts=receipts,events=events,source=ev,apical=ap,onset=on,transport=gx,owner_after=pin,W_after=w,sidecar_after=side);emit(row);out[r['key']]=row
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();root=Path(__file__).resolve().parents[3];pins=json.loads(Path(__file__).with_name('G15B_NATIVE_SOURCE_PINS.json').read_text());require(all(sha((root/k).read_bytes())==v for k,v in pins['blue'].items())and all(sha((a.repo/k).read_bytes())==v for k,v in pins['runtime'].items()),'frozen actual native source/helpers');torch0,Flat,Pair,GenerationCase,score_raw,nr,observe=rn.ar.source(a.repo.resolve(),a.assets.resolve());require(torch0 is torch,'exact native torch');require(list(inspect.signature(rn.ar.train).parameters)==['core','TokenizedDialogPair','rows','wave','scope','emit','guard'],'pinned actual training ABI');torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);start=time.monotonic()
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
   try:mapping=g14.acquired(core,gate,ss,train,emit)
   except RuntimeError as err:emit(dict(stage='terminal',status='ABSTAIN_AUTHORITY',reason=str(err),owner=pin,W=w,train_ticks=tick,release_permitted=False));return
   require(len(schedule)==144 and all(mapping[row].source_id==k for k,row in schedule),'exact actual replay source-row exposures');image=ReplayBeforeImage(ro);baseline=digest(ro.w_swr_dend_out);shield=digest(ro.shield.u_slow)
   def restore():
    image.restore();require(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick and gate.row_digest()==side and digest(ro.w_swr_dend_out)==baseline and digest(ro.shield.u_slow)==shield,'exact acquired owner and source sidecar restore')
   try:
    base=g14.panel(core,rows,ids,nr,observe,GenerationCase,score_raw,'no_replay_typed',gate,ss,emit,guard);emit(dict(stage='arm_terminal',arm='no_replay_typed',owner=pin,W=w,tick=tick,exact=sum(z['exact']for z in base.values())))
    try:
     doses=[]
     for i,(k,row) in enumerate(schedule,1):guard();doses.append(replay_step(ro,gate,mapping[row],row,'typed',lambda r:emit(dict(r,arm='common_typed_replay')),i))
    except DoseRefused as err:emit(dict(stage='terminal_pending',status='ABSTAIN_DOSE',reason=str(err),partial_updates=len(doses)));restore();emit(dict(stage='terminal',status='ABSTAIN_DOSE',owner=pin,W=w,train_ticks=tick,release_permitted=False));return
    replay_owner=nr.digest(core);replay_swr=digest(ro.w_swr_dend_out);emit(dict(stage='common_replay_terminal',owner=replay_owner,W=w,tick=tick,sidecar=side,SWR_sha=replay_swr,updates=len(doses),dose_sum=sum(doses)));require(len(doses)==144 and core.chemistry.tick==tick and nr.data_sha256(core.spiking_language_loop.w_projector)==w and gate.row_digest()==side,'actual common replay owner exact')
    try:scoreinv,confidence,donors=donor_inventory(core,gate,mapping,rows,nr,emit)
    except RuntimeError as err:restore();emit(dict(stage='terminal',status='ABSTAIN_CAL',reason=str(err),owner=pin,W=w,train_ticks=tick,release_permitted=False));return
    for arm in ARMS[1:]:
     guard();require(nr.digest(core)==replay_owner and digest(ro.w_swr_dend_out)==replay_swr,'same common replayed arm before');out=(g14.panel(core,rows,ids,nr,observe,GenerationCase,score_raw,arm,gate,ss,emit,guard,scoreinv=scoreinv)if arm=='stock_normalized'else panel(core,rows,ids,nr,observe,GenerationCase,score_raw,arm,gate,ss,emit,guard,confidence,donors,scoreinv));require(nr.digest(core)==replay_owner and digest(ro.w_swr_dend_out)==replay_swr,'same common replayed arm after');emit(dict(stage='arm_terminal',arm=arm,owner=replay_owner,W=w,tick=tick,exact=sum(z['exact']for z in out.values())))
    restore();emit(dict(stage='terminal',status='COMPLETE',owner=pin,W=w,train_ticks=tick,wall=time.monotonic()-start,release_permitted=False))
   finally:restore()
 finally:core.close()
if __name__=='__main__':main()
