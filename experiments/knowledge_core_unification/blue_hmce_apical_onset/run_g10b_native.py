#!/usr/bin/env python3
"""Prospective G10b actual native onset-only replay and matched source reader."""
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
from onset_source import SEED,ANGLE,MATCH_DOSE,source_key,live_authority,source_cue,replay_step,ReplayBeforeImage,DoseRefused,OnsetScope,receipt,digest,require,sha

EOS=50256
ARMS=('no_replay_native','no_replay_typed','native_duplicate_replay','typed_replay','rotated_replay')
CUE={'no_replay_native':'native','no_replay_typed':'typed','native_duplicate_replay':'native','typed_replay':'typed','rotated_replay':'rotated'}
REPLAY={a for a in ARMS if not a.startswith('no_replay')}
def source_design():
    """Pure source inventory; no owner, teacher separately computed in inventory."""
    out=[]
    for pi,(left,right) in enumerate(((0,1),(4,5))):
        for query in (0,1):
            pair=f'{pi}-{query}'
            for group in (left,right):
                # New context/template/facts vs G7b, both homonym families share
                # all fields except actual refs. Held literal template toggled.
                ori=1 if pi==0 else 0;template=1;context=1;num=1;cat=1 if pi==0 else 0;alias=0
                for split,tmp in (('train',template),('heldout',1-template)):
                    bits=(ori,tmp,context,query,num,cat,alias);spec=cross.source(group,bits,'B')
                    s=Source(spec.source_id,0,spec.raw,split,'B',spec.template);out.append((s,spec,pair,group))
    require(len(out)==16 and len({s.raw for s,_,_,_ in out})==16,'fresh distinct paired source inventory')
    return out
def inventory(core):
    out=source_design();ss=[];rows=[]
    for s,spec,pair,group in out:
        k=source_key(s);teacher=cross.required_response(spec.raw);require(teacher.encode()not in s.raw,'arbitrary hidden badge absent actual raw')
        ids=tuple(core.encode_text(s.prompt));t=tuple(core.encode_text(teacher));require(len(t)==1 and core.decode_tokens(list(t)).strip()==teacher and EOS not in ids and EOS not in t,'actual single hidden native BPE content')
        ss.append(s);rows.append(dict(key=s.source_id,prompt=s.prompt,prompt_ids=ids,response=teacher,response_ids=t,split=s.split,phase='B',template=s.template,raw_sha=s.digest,pair=pair,group=group,source_key=repr(k)))
    train=[r for r in rows if r['split']=='train'];held=[r for r in rows if r['split']=='heldout'];require(len(train)==len(held)==8 and len({r['prompt_ids']for r in rows})==16,'exact native source BPE inventory')
    for pair in sorted({r['pair']for r in rows}):
        z=[r for r in train if r['pair']==pair];require(len(z)==2 and z[0]['source_key']!=z[1]['source_key']and z[0]['response_ids']!=z[1]['response_ids'],'opposite hidden target pair for metric only')
    for r in held:
        require(sum(x['source_key']==r['source_key']and x['pair']==r['pair']for x in train)==1,'held literal template shares witnessed source key')
    return ss,rows,train

def panel(core,rows,ids,nr,observe,GenerationCase,score_raw,arm,gate,ss,emit,guard):
    out={};pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);side=gate.row_digest();lookup={s.source_id:s for s in ss}
    with nr.ExternalEvaluationBackupCache()as cache:
        for r in rows:
            guard();want=list(r['response_ids'])+[EOS];ref=GenerationCase(r['key'],r['pair'],r['prompt'],(r['response'],));ev=[];ap=[];on=[];s=lookup[r['key']]
            def g(z):ev.append(z);emit(z)
            with core.evaluation_context(external_backup_cache=cache):
                with contextlib.ExitStack()as stack:
                    stack.enter_context(gate.scope());stack.enter_context(g2.source_scope(core,ss,gate,g,False));prov=WitnessDiagnostics(core,r['raw_sha'],ap.append,enable_apical=True);stack.enter_context(prov.scope());stack.enter_context(passive(core,ap.append));stack.enter_context(OnsetScope(core,gate,prov,s,CUE[arm],on.append).scope());events=stack.enter_context(rn.cap.observe_source(core,'stock'));ranks,receipts=stack.enter_context(observe(core,want,ids,1));gen=core.pure_neural_generate_response(r['prompt'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
                end=int(core.chemistry.tick);check=nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=tick,end_tick=end,max_tokens=2,recovery=1,release=True);raw=score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-tick,max_tokens=2,expected_vocab_count=50257);raw.update(check)
            require(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick and gate.row_digest()==side,'exact acquired arm owner/W/clock/sidecar restore')
            phys=[e for e in events if e['stage']=='physical'];require([e['tick']for e in phys]==list(range(tick+1,end+1)),'actual native physical capture')
            exact=raw['decision_ids']==want and raw['learned_eos']and raw['eventless_decisions']==0 and raw['observed_output'].strip()==r['response'];row=dict(stage='panel',tag='post',arm=arm,key=r['key'],pair=r['pair'],split=r['split'],expected=want,exact=exact,actual=raw,ranks=ranks,receipts=receipts,events=events,source=ev,apical=ap,onset=on,owner_after=pin,W_after=w,sidecar_after=side);emit(row);out[r['key']]=row
    return out

def acquired_authority(core,gate,ss,train,emit):
    ro=core.dendritic_plateau_readout;lookup={s.source_id:s for s in ss};mapping={};actual=[]
    require(len(gate.rows)==len(ro.w_ca3_attractors)==8,'exact eight acquired native rows')
    for r in train:
        s=lookup[r['key']];k=source_key(s);eligible=[i for i,z in enumerate(gate.rows)if z=={k}];require(len(eligible)==1,'one unique acquired source row');row=eligible[0];kk,trace,base=live_authority(ro,gate,s,row)
        require(kk==k and len(trace)>=1,'actual live unique trace')
        require(row not in mapping,'distinct source row');mapping[row]=s
        actual.append(dict(row=row,source=s.source_id,source_sha=s.digest,source_key=repr(k),trace_status=ro.episode_trace_status(row),trace=list(trace),trace_tensor=receipt(ro.w_episode_trace[row]),trace_len=int(ro.w_episode_trace_len[row]),pole=receipt(base)))
    require(set(mapping)==set(range(8)),'eight actual source-key native rows')
    emit(dict(stage='acquired_rows',rows=actual,active_tokens=list(ro.col_to_tok),SWR_sha=digest(ro.w_swr_dend_out),SWR_active=receipt(ro.w_swr_dend_out[:,:len(ro.col_to_tok)]),SWR_inactive_sha=digest(ro.w_swr_dend_out[:,len(ro.col_to_tok):]),base_W_sha=digest(ro.w_dend_out),core_W_sha=digest(ro.w_core_dend_out),shield_sha=digest(ro.shield.u_slow)))
    return mapping

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();parent=Path(__file__).resolve().parent.parent;pins=json.loads(Path(__file__).with_name('G10B_SOURCE_PINS.json').read_text());require(all(sha((parent/k).read_bytes())==v for k,v in pins.items()),'frozen exact source/native seams')
    native_pins={'ziwago/cognition/language/readout.py':'0ce3bfb9329bd5feabb18dc34f519962e99d7b8c4bcfe74d6d64c27b85a9c519','ziwago/cognition/language/parts/readout_math.py':'a86fb528024119647bea157e0e82fe528cfafe908f83b40f8b4072555c13205f','ziwago/cognition/language/parts/banks.py':'dfece18a5a04bd6b06e59fd911cd47dc79738433aea055f163f608529f1f2294','ziwago/organism/flat.py':'65a3d70f2b944a4e4b4f0421fe7eeb1f2cc2354c4b087f61d2ec62b12165dd30'}
    require(all(sha((a.repo/k).read_bytes())==v for k,v in native_pins.items()),'pinned actual native readout/source/runtime')
    torch0,Flat,Pair,GenerationCase,score_raw,nr,observe=rn.ar.source(a.repo.resolve(),a.assets.resolve());require(torch0 is torch,'exact native torch provider')
    require(list(inspect.signature(rn.ar.train).parameters)==['core','TokenizedDialogPair','rows','wave','scope','emit','guard'],'pinned actual 7-argument native training')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);start=time.monotonic()
    def guard():require(time.monotonic()-start<2700 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded disposable native read owner')
    core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
    try:
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids);ss,rows,train=inventory(core);prior=nr.digest(core);priorW=nr.data_sha256(core.spiking_language_loop.w_projector)
        with a.out.open('x')as file:
            def emit(r):file.write(json.dumps(r,separators=(',',':'),allow_nan=False,sort_keys=True)+'\n');file.flush()
            gate=Gate(core,ss,'keyed',emit,key_fn=source_key,parse_fn=cross.parse);emit(dict(stage='start',seed=SEED,runtime=rn.ar.RUNTIME,cases=rows,pins=pins,native_pins=native_pins,arms=ARMS,owner=prior,W=priorW,angle=ANGLE,replay_dose=MATCH_DOSE))
            actual_schedule=[]
            for wave in (1,2,3):
                schedule=[train[(i*3+wave)%8]for j in range(4)for i in range(8)];scope=rn.ar.PositionScope(core.spiking_language_loop,'stock_observe')
                with gate.scope([r['key']for r in schedule]),g2.source_scope(core,ss,gate,emit,True),rn.a2917.observe_training(core,Flat,'stock',schedule,wave,emit,nr,guard):t=rn.ar.train(core,Pair,schedule,wave,scope,emit,guard)
                require(t['physical_ticks']==320 and len(gate.writes)==32 and len(gate.traces)==32,'actual keyed native dose and trace registration')
                require(all(gate.writes[i]['source']==schedule[i]['key']and gate.writes[i]['row']==gate.traces[i]for i in range(32)),'actual registered replay exposure schedule')
                actual_schedule.extend((x['source'],x['row'])for x in gate.writes)
            pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);side=gate.row_digest();ro=core.dendritic_plateau_readout
            emit(dict(stage='trained',owner=pin,W=w,tick=tick,sidecar=side,rows=len(gate.rows),actual_trace_status=[ro.episode_trace_status(i)for i in range(len(gate.rows))]));require(tick==960,'actual96 lesson clock')
            try:mapping=acquired_authority(core,gate,ss,train,emit)
            except RuntimeError as err:
                emit(dict(stage='terminal',status='ABSTAIN_AUTHORITY',reason=str(err),owner=pin,W=w,train_ticks=tick,release_permitted=False));return
            require(len(actual_schedule)==96 and all(mapping[row].source_id==k for k,row in actual_schedule),'actual96 row/source replay exposures')
            require(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and gate.row_digest()==side,'authority observation did not alter owner')
            image=ReplayBeforeImage(ro);baseline_swr=digest(ro.w_swr_dend_out);baseline_shield=digest(ro.shield.u_slow)
            def restore():
                require(core.dendritic_plateau_readout is ro and gate.ro is ro,'same live native owner and Gate')
                image.restore();require(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick and gate.row_digest()==side and digest(ro.w_swr_dend_out)==baseline_swr and digest(ro.shield.u_slow)==baseline_shield,'full exact acquired owner+sidecar restore')
            for arm in ARMS:
                guard();restore();log=lambda r:emit(dict(r,arm=arm));log(dict(stage='arm_start',owner=pin,W=w,tick=tick,sidecar=side,SWR_sha=baseline_swr,shield_sha=baseline_shield));doses=[]
                try:
                    if arm in REPLAY:
                        for i,(k,row) in enumerate(actual_schedule,1):
                            guard();doses.append(replay_step(ro,gate,mapping[row],row,CUE[arm],log,i))
                    require(len(doses)==(96 if arm in REPLAY else 0)and core.chemistry.tick==tick and nr.data_sha256(core.spiking_language_loop.w_projector)==w and gate.row_digest()==side,'actual replay exposure/clock/W_SLL/sidecar')
                    arm_owner=nr.digest(core);log(dict(stage='arm_replay_terminal',status='COMPLETE',updates=len(doses),dose_sum=sum(doses),SWR_sha=digest(ro.w_swr_dend_out),shield_sha=digest(ro.shield.u_slow),owner=arm_owner,W=w,tick=tick,sidecar=side))
                    out=panel(core,rows,ids,nr,observe,GenerationCase,score_raw,arm,gate,ss,emit,guard)
                    require(nr.digest(core)==arm_owner and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick and gate.row_digest()==side,'actual replayed acquired owner exact after read panels')
                    log(dict(stage='arm_terminal',status='COMPLETE',exact=sum(z['exact']for z in out.values()),first_eventful=sum(z['ranks'][0]['eventful']for z in out.values()),onset_witnesses=sum(any(q['stage']=='onset_native_score_context'for q in z['onset'])for z in out.values()),owner=arm_owner,W=w,tick=tick,sidecar=side))
                except DoseRefused as err:
                    log(dict(stage='arm_terminal',status='ABSTAIN_DOSE',reason=str(err),partial_updates=len(doses),partial_dose_sum=sum(doses),owner=nr.digest(core),W=w,tick=tick,sidecar=side))
                finally:
                    restore();log(dict(stage='arm_restored',owner=pin,W=w,tick=tick,sidecar=side,SWR_sha=baseline_swr,shield_sha=baseline_shield))
            emit(dict(stage='terminal',status='COMPLETE',owner=pin,W=w,train_ticks=tick,wall=time.monotonic()-start,release_permitted=False))
    finally:core.close()
if __name__=='__main__':main()
