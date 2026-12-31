"""Small bounded independent CPU native owner for ordered-path feasibility.
Uses minimum legal 2x128 coincidence cortical representation and full vocabulary, not full-model qualification.
Fresh literal codebook and opposite omitted-pair orientation. No expensive
HMT sweep or all-arm raw factorial; acquire single skills, CAL gate, then
same-owner matched carrier comparison if actually qualified."""
import argparse,json,random,time,contextlib
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from ..blue_wave17_hypergraph.native_candidate import Flat,ASSETS,scoped as source_scope,req,data_sha256,GenerationCase,run_native_generation_probe,TokenizedDialogPair
from ..blue_wave17_native_policy.native_profiles import PROFILES
from ..blue_wave17_phase_isolation.projection import scoped as phase_scope
from .wave23_ordered_skills import prepare,text,CAL_FORM,bank_capture
from .wave23_pair_learning import measure

def run(seed,assets,out,deadline):
    req(seed==11839,'fresh predeclared small native seed')
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    train,code,states,words,combined,prov=prepare(seed,assets)
    req(tuple(words)!=('marble','velvet','copper'),'distinct literal codebook')
    for f,h in ASSETS.items():req(sha256((assets/'data/gpt2'/f).read_bytes()).hexdigest()==h,'exact BPE')
    cfg,_,modules=PROFILES['fullwindow_bank'];core=Flat(assets,workers=1,cpu_threads=1,seed=seed,integration_config=cfg,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    d=dict(seed=seed,status='training',shape=[2,128],speech_representation='coincidence',phase_projection=True,scope='minimum_legal_coincidence_cpu_full_vocab_native_path_feasibility',source=prov,combined=combined,arms={},cal_history=[],weights=[],train_ticks=0)
    def save():
        t=out.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2,allow_nan=False));t.replace(out)
    save()
    try:
        core.spiking_language_loop.ensure_tokens(list(range(50257)));req(list(core.spiking_language_loop.token_ids)==list(range(50257)),'complete vocab');core.configure_online_learning(enabled=False);d['pristine']=data_sha256(core.export_runtime_state())
        for r in train:
            t=core.encode_text(r['answer']);req(len(t)==1 and t[0]not in core.encode_text(r['prompt']),'hidden single teacher')
        for r in combined: req(len(core.encode_text(r['expected']))==2 and not set(core.encode_text(r['expected']))&set(core.encode_text(r['prompt'])),'hidden ordered teacher')
        rec=[];tick=int(core.chemistry.tick)
        with phase_scope('phase_split',seed+291,[]):
            for wave in range(3):
                with source_scope(core,code,'bound',None,rec):
                    rng=np.random.default_rng(seed+wave+500)
                    schedule=[train[i]for _ in range(2)for i in rng.permutation(len(train))]
                    pairs=[TokenizedDialogPair('blue23-small-native-single',core.encode_text(r['prompt']),core.encode_text(r['answer']))for r in schedule]
                    rep=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave+1,training_modules=modules)
                    d['weights'].append({k:v for k,v in rep.items()if isinstance(v,(int,float))and ('delta_norm'in k or 'spiking_updates'in k)})
                d['train_ticks']=int(core.chemistry.tick)-tick;save();print('wave',wave+1,d['train_ticks'],flush=True)
            bank={}
            for attempt in range(2):
                frozen=data_sha256(core.export_runtime_state());d['frozen_pin']=frozen
                cases=[GenerationCase(r['key'],'cal_single',text(r['visible'],CAL_FORM),(r['answer'],))for r in train]
                cal_rec=[]
                with source_scope(core,code,'bound',None,cal_rec):cal=run_native_generation_probe(core,cases,max_tokens=3,max_physical_ticks=15000,max_seconds=420.,release_adaptation=False)
                req(data_sha256(core.export_runtime_state())==frozen,'same owner after CAL')
                d['cal_history'].append(cal);d['cal']=cal
                bank,audit=bank_capture(core,code,train,rec,cal,cal_rec)
                idx={}
                for k,(_,i,_,_) in bank.items():idx.setdefault(i,set()).add(states[k])
                bank={k:v for k,v in bank.items()if len(idx[v[1]])==1}
                req(data_sha256(core.export_runtime_state())==frozen,'same owner after physical CAL bank')
                d['bank_audit']=audit;d['qualified_bank_size']=len(bank);d['bank_states']=sorted({states[k]for k in bank});save()
                print('cal',attempt,cal['completed_correct'],'bank',len(bank),d['bank_states'],flush=True)
                if len(d['bank_states'])==3 or attempt==1 or time.time()+360>deadline:break
                # Fixed extra exposure only if not all three skills were
                # qualified by CAL. No joint/free held outcome consulted.
                with source_scope(core,code,'bound',None,rec):
                    rng=np.random.default_rng(seed+503)
                    schedule=[train[i]for _ in range(2)for i in rng.permutation(len(train))]
                    pairs=[TokenizedDialogPair('blue23-small-native-single',core.encode_text(r['prompt']),core.encode_text(r['answer']))for r in schedule]
                    rep=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=4,training_modules=modules)
                d['train_ticks']=int(core.chemistry.tick)-tick;save()
        d['status']='single_acquisition_complete';d['total_actual_ticks']=d['train_ticks']+sum(x['physical_ticks']for x in d['cal_history']);save()
        if len(d['bank_states'])==3 and time.time()+360<deadline:
            q=measure(core,code,train,combined,bank,cal,seed,out.with_name(out.stem+'_pair_learning.json'),deadline=deadline)
            d['pair_learning_status']=q['status'];save()
        else:d['pair_learning_status']='source_skill_gate_refused_or_deadline'
        d['status']='complete';save()
    except BaseException as e:d.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
    finally:core.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--deadline',type=float,required=True);a=p.parse_args();run(a.seed,a.assets,a.out,a.deadline)
