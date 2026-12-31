"""M216 matched native content/termination curriculum diagnostic.
Diagnostic one-word positive/negative yaw answers, identical BPE prompt
across distinct source motions. Train native temporal mesh via real local
credit and full vocabulary; no external logits, mask or forced tokens.
Frozen richer dendritic input only, source observations actual KIT.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from .benchmark_kit_motion_caption import rows,physical
from .benchmark_kit_signed_operators import effect
from .local_dendritic_intervention import pin
from ziwago.cortex.source_qualified_afferent import FrozenSourceAfferent
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256

def run(core,seed,rs,schedule):
    groups=sorted({r['group'] for r in rs});rng=np.random.default_rng(seed);groups=list(rng.permutation(groups));fit=set(groups[:int(.65*len(groups))]);fi=[i for i,r in enumerate(rs) if r['group'] in fit];he=[i for i,r in enumerate(rs) if r['group'] not in fit]
    Y=np.stack([effect(r) for r in rs]);f0=np.stack([physical(r,0) for r in rs]);fm=f0[fi].mean(0);fs=np.maximum(f0[fi].std(0),.05);R=rng.choice((-1.,1.),size=(256,f0.shape[1]))/np.sqrt(f0.shape[1]);M=(f0-fm)/fs@R.T
    def select(ids,sign,n):
        z=[i for i in ids if Y[i,2]*sign>=np.pi/2 and np.linalg.norm(M[i])>1e-12];rng.shuffle(z);chosen=[];people=set()
        for i in z:
            if rs[i]['group'] in people:continue
            chosen.append(i);people.add(rs[i]['group'])
            if len(chosen)>=n:break
        return chosen
    train=select(fi,-1,6)+select(fi,1,6);test=select(he,-1,4)+select(he,1,4)
    if len(train)<8 or not test:return dict(seed=seed,qualified=False,train=len(train),test=len(test))
    prompt='What is the direction of rotation?';s_ids=core.encode_text(prompt)
    texts={-1:'negative rotation',1:'positive rotation'};targets={s:core.encode_text(q) for s,q in texts.items()}
    assert all(len(v)==2 for v in targets.values()) and len(set(tuple(v) for v in targets.values()))==2
    core.online_learning_enabled=False;core.external_online_learning_allowed=False;core.dialogue_writes_enabled=False
    columns=core.moe_cortex.columns;stock=[c.dendrite for c in columns]
    def field(i):return M[i]
    def rich(v):
        for c in columns:
            x=torch.as_tensor(v,dtype=c.dendrite.w_syn.dtype,device=c.dendrite.w_syn.device)
            c.dendrite.set_rich(x,absent=float(torch.linalg.vector_norm(x))<=1e-12)
    for k,c in enumerate(columns):c.dendrite=FrozenSourceAfferent(c.dendrite,torch.as_tensor(field(train[0]),dtype=c.dendrite.w_syn.dtype),seed=seed+214031+k,gain=2.)
    fixed_m=[pin(c.dendrite.w_syn) for c in columns]
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
    warm=0.
    for q in ('standing','turn slowly','turn around','move forward','stay still','walking','step to the side','stand upright'):
        x=core.compute_stimulus_vec64(core.encode_text(q))
        for _ in range(8):warm+=float(core._single_tick_cortical_step(x,hippocampal_learning_override=False).zone_spikes.detach().float().sum())
    core.learning_enabled=True;core.life.learning_enabled=True;core.spiking_language_loop.learning_enabled=True
    report=[]
    def learning(enabled):
        core.learning_enabled=enabled;core.life.learning_enabled=enabled;core.spiking_language_loop.learning_enabled=enabled
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    def audit(ids,controls):
        learning(False)
        base=core.export_runtime_state();root=digest();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate()
        copies=[c.dendrite for c in columns]
        def restore():
            for c,d in zip(columns,copies):c.dendrite=d
            core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
            torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr);assert digest()==root
        trials=[]
        try:
            for i in ids:
                sign=1 if Y[i,2]>0 else -1
                op=next(j for j in test if (Y[j,2]>0)!=(sign>0))
                fields={'actual':field(i)}
                if controls:fields.update(zero_m=np.zeros(256),opposite_m=field(op))
                row=dict(expected=texts[sign],split='fit' if i in train else 'held',responses={})
                for mode,f in fields.items():
                    restore();rich(f)
                    trace=core.teacher_forced_likelihood(prompt,texts[sign],native_trace_diagnostics=True)
                    restore();rich(f)
                    r=core.pure_neural_generate_response(prompt,max_tokens=5,use_ngrams=False,enable_multi_hop=False,release_adaptation=False)
                    ans=r.get('pure_weight_generated_response','').strip().lower()
                    row['responses'][mode]=dict(text=ans,exact=ans==texts[sign],tokens=r.get('generated_tokens_count',0),finish=r.get('generation_finish_reason'),eos=bool(r.get('eos_selected',False)),trace=trace)
                    assert fixed_m==[pin(c.dendrite.w_syn) for c in columns]
                trials.append(row)
            return trials
        finally:restore();learning(True)
    checkpoints=[]
    mini=[train[0],train[6],test[0],test[-1]]
    for wave,final in enumerate(schedule):
        order=list(rng.permutation(train));n=events=updates=0
        tick_start=int(core.chemistry.tick)
        for i in order:
            rich(field(i));sign=1 if Y[i,2]>0 else -1
            r=core.train_wave_with_neuromodulator_reward([TokenizedDialogPair('KIT-observed-rotation',list(s_ids),list(targets[sign]),quality_reward_hint=2.8,is_final=final)],wave_idx=wave+1,training_modules=('spiking',))
            n+=int(r.get('spiking_token_updates',0));events+=int(r.get('spiking_zonal_event_tokens',0));updates+=int(r.get('spiking_mesh_winner_tokens',0))
        assert fixed_m==[pin(c.dendrite.w_syn) for c in columns]
        report.append(dict(wave=wave+1,final=final,target_opportunities=len(train)*(2+int(final)),updates=n,zonal_event_tokens=events,mesh_winner_tokens=updates,physical_ticks=int(core.chemistry.tick)-tick_start))
        print(seed,report[-1],flush=True)
        if wave==len(schedule)-1 or (not final and schedule[wave+1]):
            results=audit(test+[train[0],train[6]] if wave==len(schedule)-1 else mini,wave==len(schedule)-1)
            checkpoints.append(dict(wave=wave+1,results=results));print(seed,'audit',wave+1,[(r['split'],r['expected'],r['responses']['actual']['text']) for r in results],flush=True)
    return dict(seed=seed,qualified=True,train=len(train),test=len(test),targets={str(s):v for s,v in targets.items()},waves=report,full_vocab=len(core.spiking_language_loop.token_ids),warm_spikes=warm,checkpoints=checkpoints,rollback_exact=True)
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--mode',choices=('standard','staged'),required=True);p.add_argument('--seed',type=int,default=214101);a=p.parse_args();torch.set_num_threads(1)
    rs,manifest=rows(a.assets,a.limit);seed=a.seed
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,seed,rs,[True]*4 if a.mode=="standard" else [False]*3+[True]*2);print(a.mode,"complete",flush=True)
    finally:core.close()
    a.out.write_text(json.dumps(dict(scope='matched target opportunity count native content/termination curriculum, observed KIT yaw, frozen source afferent, no logit manipulation',mode=a.mode,source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,result=r,complete=True),indent=2,sort_keys=True)+'\n')
