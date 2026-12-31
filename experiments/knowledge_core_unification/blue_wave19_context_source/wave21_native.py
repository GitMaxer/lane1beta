"""Wave21A: class-balanced acquisition, gated physical readout localizer.
Same exposed seed 11303 as Wave20B; independent seed 11311 is confirmation.
Native hooks observe only actual prediction receipts; no teacher at free read.
"""
import argparse,json,random,time,contextlib
from pathlib import Path
from hashlib import sha256
from collections import Counter
from functools import wraps
import numpy as np
import torch
from ..blue_wave17_hypergraph.native_candidate import (Flat,ASSETS,scoped as source_scope,req,data_sha256,GenerationCase,run_native_generation_probe,TokenizedDialogPair)
from ..blue_wave17_native_policy.native_profiles import PROFILES
from ..blue_wave17_phase_isolation.projection import scoped as phase_scope
from ..blue_wave17_content_credit.audit import vector,pin,score,cols
from ziwago.cortex.spiking_language import SpikingLanguageLoop,_PREDICTIONS
from .native_signed_reserve import prepare
SEEDS=(11303,11311,11317,11321)

WORDS=('copper','marble','velvet','gold','silver')

def phys(out):
    z={}
    for key in ('presented_input','combined_spikes','mesh_activity','combined_l5_drive','zone_spikes'):
        t=getattr(out,key,None)
        if torch.is_tensor(t):
            v=vector(t);z[key]=dict(shape=list(v.shape),sha=sha256(v.tobytes()).hexdigest(),nonzero=int(np.count_nonzero(v)),norm=float(np.linalg.norm(v)))
            if key in ('presented_input','mesh_activity','combined_spikes'):z[key]['vector']=v.reshape(-1).tolist()
    return z

@contextlib.contextmanager
def observing(path):
    train=Flat.train_wave_with_neuromodulator_reward;learn=SpikingLanguageLoop.learn;gen=Flat.pure_neural_generate_response;dist=Flat._language_token_distribution
    stack=[];current_core=None
    with path.open('w') as stream:
        def emit(d):stream.write(json.dumps(d,allow_nan=False,separators=(',',':'))+'\n');stream.flush()
        def ids(core):
            req(all(len(core.encode_text(w))==1 for w in WORDS),'five exact BPE targets');return (*(core.encode_text(w)[0]for w in WORDS),core.eos_token_id)
        @wraps(train)
        def tr(self,pairs,wave_idx=1,*args,**kwargs):
            nonlocal current_core
            current_core=self;stack.append(('teacher',wave_idx));emit(dict(kind='train_begin',wave=wave_idx,pairs=[dict(stimulus=p.stimulus_ids,response=p.response_ids)for p in pairs],probe_tokens=ids(self)))
            try:return train(self,pairs,wave_idx,*args,**kwargs)
            finally:stack.pop();emit(dict(kind='train_end',wave=wave_idx))
        @wraps(learn)
        def le(self,cortical_out,target_token,token_ids=None,task_modulation=1.,modulators=None):
            if not stack or stack[-1][0]!='teacher' or current_core is None or self is not current_core.spiking_language_loop:return learn(self,cortical_out,target_token,token_ids,task_modulation,modulators)
            receipt=_PREDICTIONS.get(self);req(receipt is not None and receipt[0] is cortical_out,'live actual prediction receipt')
            probe=ids(current_core);before=cols(self,probe);read=vector(self.decoder_input(self.last_features)).copy();raw=vector(self.last_features).copy();scores=score(receipt[2],self.token_ids,probe)
            onset=bool(cortical_out.language_onset);event=bool(self.last_spike_nonzero);ticks=[int(f.tick_id)for f in cortical_out.zone_event_frames];physical=phys(cortical_out)
            closure=float(np.max(abs(before@read-np.array([scores['probe'][str(t)]['score']for t in probe]))))
            result=learn(self,cortical_out,target_token,token_ids,task_modulation,modulators);after=cols(self,probe)
            emit(dict(kind='teacher',wave=stack[-1][1],target=int(target_token),onset=onset,eventful=event,ticks=ticks,score=scores,read=read.tolist(),raw_features=raw.tolist(),physical=physical,w_before=before.tolist(),w_after=after.tolist(),closure=closure,update={k:v for k,v in result.items()if isinstance(v,(bool,int,float,str)) or v is None}));return result
        @wraps(gen)
        def ge(self,user_utterance,*args,**kwargs):
            nonlocal current_core
            current_core=self;stack.append(('free',user_utterance));emit(dict(kind='free_begin',prompt=user_utterance))
            try:return gen(self,user_utterance,*args,**kwargs)
            finally:stack.pop();emit(dict(kind='free_end',prompt=user_utterance))
        @wraps(dist)
        def di(self,q_vec,prefix,pos,*args,**kwargs):
            result=dist(self,q_vec,prefix,pos,*args,**kwargs)
            if stack and stack[-1][0]=='free':
                tokens,logits,out,l5=result;loop=self.spiking_language_loop;probe=ids(self);read=vector(loop.decoder_input(loop.last_features)).copy();raw=vector(loop.last_features).copy();w=cols(loop,probe);s=score(logits,tokens,probe);closure=float(np.max(abs(w@read-np.array([s['probe'][str(t)]['score']for t in probe]))))
                emit(dict(kind='free',prompt=stack[-1][1],pos=int(pos),prefix=list(prefix),eventful=bool(loop.last_spike_nonzero),ticks=[int(f.tick_id)for f in out.zone_event_frames],q=vector(q_vec).tolist(),score=s,read=read.tolist(),raw_features=raw.tolist(),physical=phys(out),w=w.tolist(),closure=closure))
            return result
        Flat.train_wave_with_neuromodulator_reward=tr;SpikingLanguageLoop.learn=le;Flat.pure_neural_generate_response=ge;Flat._language_token_distribution=di
        try:yield emit
        finally:Flat.train_wave_with_neuromodulator_reward=train;SpikingLanguageLoop.learn=learn;Flat.pure_neural_generate_response=gen;Flat._language_token_distribution=dist

def run(seed,assets,out,trace,*,balanced=True,force_full=False,budget_matched_skew=False,gate_only=False,adaptive_dose=False):
    req(seed in SEEDS,'predeclared native sensitivity seeds');torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    for f,h in ASSETS.items():req(sha256((assets/'data/gpt2'/f).read_bytes()).hexdigest()==h,'exact BPE')
    rows,arm_codes,prov=prepare(seed,assets);cfg,shape,modules=PROFILES['fullwindow_bank'];core=Flat(assets,workers=1,cpu_threads=1,seed=seed,integration_config=cfg,cortical_shape=shape,speech_representation='coincidence',collect_telemetry=False)
    result=dict(seed=seed,cases=rows,source=prov,arms={},candidate_only=True,scope='native_signed_reserve_class_exposure_diagnostic',class_exposure_balanced=balanced,budget_matched_skew=budget_matched_skew,gate_only=gate_only,adaptive_dose=adaptive_dose);started=time.monotonic()
    def save():
        tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,allow_nan=False));tmp.replace(out)
    try:
        core.spiking_language_loop.ensure_tokens(list(range(50257)));req(list(core.spiking_language_loop.token_ids)==list(range(50257)),'complete vocab');core.configure_online_learning(enabled=False);result['pristine']=data_sha256(core.export_runtime_state())
        cases=[GenerationCase(r['key'],r['split'],r['prompt'],(r['answer'],))for r in rows];training=[r for r in rows if r['split']in ('old_train','cal_train')];req(len(training)==19,'19 distinct calibration/old cases');traincases=[r for r in cases if r.family_id in ('old_train','cal_train')]
        phase=[];records=[];weights=[]
        with observing(trace) as emit,phase_scope('phase_split',seed+291,phase):
            with source_scope(core,arm_codes['exact'],'bound',None,records):
                emit(dict(kind='stage',name='pristine'));pre=run_native_generation_probe(core,traincases,max_tokens=3,max_physical_ticks=15000,max_seconds=600.,release_adaptation=False)
                records.clear();tick=int(core.chemistry.tick)
                for wave in range(3):
                    rng=np.random.default_rng(seed+wave+500)
                    if adaptive_dose and wave>0:
                        from .wave21_dose import allocate,teacher_debt,schedule_for
                        labels={core.encode_text(w)[0]:w for w in WORDS};debt,observed=teacher_debt(trace,wave,labels);quotas=allocate(debt);schedule=schedule_for(training,quotas,rng)
                        result.setdefault('dose_controller',[]).append(dict(source_wave=wave,debts=debt,observed=observed,quotas=quotas))
                    elif budget_matched_skew:
                        # Preserve approximate original 10:4 per-class ratio,
                        # but match the balanced arm's 50 lessons per wave.
                        groups={w:[r for r in training if r['answer']==w]for w in WORDS}
                        quotas={w:13 for w in WORDS[:3]};quotas[WORDS[3+wave%2]]=5;quotas[WORDS[4-wave%2]]=6
                        items=[]
                        for w,grp in groups.items():
                            while len([r for r in items if r['answer']==w])<quotas[w]:
                                remaining=quotas[w]-len([r for r in items if r['answer']==w]);items.extend(grp[i]for i in rng.permutation(len(grp))[:remaining])
                        req(len(items)==50 and dict(Counter(r['answer']for r in items))==quotas,'same lesson count, skewed target exposure');schedule=[items[i]for i in rng.permutation(len(items))]
                    elif balanced:
                        counts=Counter(r['answer']for r in training);req(sorted(counts.values())==[2,2,5,5,5],'complete balanced class inventory')
                        items=[r for r in training for _ in range(10//counts[r['answer']])];schedule=[items[i]for i in rng.permutation(len(items))];req(set(Counter(r['answer']for r in schedule).values())=={10},'matched teacher class exposure')
                    else:schedule=[training[i]for i in rng.permutation(len(training))]+[training[i]for i in rng.permutation(len(training))]
                    result.setdefault('teacher_exposures',[]).append(dict(Counter(r['answer']for r in schedule)))
                    pairs=[TokenizedDialogPair('blue21-signed-reserve-calibration',core.encode_text(r['prompt']),core.encode_text(r['answer']))for r in schedule]
                    report=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave+1,training_modules=modules)
                    weights.append({k:v for k,v in report.items()if isinstance(v,(int,float))and ('delta_norm'in k or 'spiking_updates'in k or 'tokens_trained'in k or 'eos_targets'in k)})
                    result.update(status='training',pre=pre,train_ticks=int(core.chemistry.tick)-tick,weights=weights,train_records=records);save();print('wave',wave+1,'ticks',result['train_ticks'],flush=True)
            trained=data_sha256(core.export_runtime_state());result['trained_pin']=trained;save()
            emit(dict(kind='stage',name='gate'));rec=[]
            with source_scope(core,arm_codes['exact'],'bound',None,rec):gate=run_native_generation_probe(core,traincases,max_tokens=3,max_physical_ticks=15000,max_seconds=600.,release_adaptation=False)
            req(data_sha256(core.export_runtime_state())==trained,'exact full owner after gate')
            qualified=all(r['completed_correct'] for r in gate['rows']if r['family_id']=='cal_train');result.update(status='gate',gate=dict(post=gate,transport=rec,qualified=qualified),phase_records=phase);save();print('CAL gate',qualified,'correct',gate['completed_correct'],flush=True)
            # Negative gate is still a complete localization run, not an excuse
            # to spend additional physical ticks on unlearned held labels.
            if not gate_only and (qualified or force_full):
                for mode,cc in arm_codes.items():
                    emit(dict(kind='stage',name=mode));rec=[]
                    with source_scope(core,cc,'bound',None,rec):post=run_native_generation_probe(core,cases,max_tokens=3,max_physical_ticks=15000,max_seconds=600.,release_adaptation=False)
                    req(data_sha256(core.export_runtime_state())==trained,'exact frozen native owner');result['arms'][mode]=dict(post=post,transport=rec);result.update(status='evaluation',phase_records=phase);save();print(mode,post['completed_correct'],flush=True)
        result.update(status='complete',total_actual_ticks=result['train_ticks']+pre['physical_ticks']+gate['physical_ticks']+sum(a['post']['physical_ticks']for a in result['arms'].values()),wall_seconds=time.monotonic()-started);save()
    except BaseException as e:result.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--trace',type=Path,required=True);p.add_argument('--unbalanced',action='store_true');p.add_argument('--force-full',action='store_true');p.add_argument('--budget-matched-skew',action='store_true');p.add_argument('--gate-only',action='store_true');p.add_argument('--adaptive-dose',action='store_true');a=p.parse_args();run(a.seed,a.assets,a.out,a.trace,balanced=not (a.unbalanced or a.budget_matched_skew),force_full=a.force_full,budget_matched_skew=a.budget_matched_skew,gate_only=a.gate_only,adaptive_dose=a.adaptive_dose)
