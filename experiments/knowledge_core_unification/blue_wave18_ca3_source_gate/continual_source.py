"""Wave18J: native same-owner source-bound continual A→B/B→A.

Both source laws independently acquired in canonical HKB cohorts, no target
token in transport. Explicit full codebook coverage before any run. Source
cue helps actual CA3 prep; no always-correct row substitution or adaptive W
protection. Stage2 runs only if stage1 all six training answers + >=12/18
free content+EOS. This tests ordinary native continual acquisition; knowledge
source remains an experimental sidecar, not autonomous semantic extraction.
"""
import argparse,json,random,time
from pathlib import Path
from hashlib import sha256
from collections import Counter
import numpy as np
import torch
from ..blue_wave17_hypergraph.native_candidate import (Flat,ASSETS,design,scoped,req,
    compile_sham,interact,GAIN,data_sha256,GenerationCase,run_native_generation_probe,TokenizedDialogPair)
from ..blue_wave17_native_policy.native_profiles import PROFILES
from ..blue_wave17_phase_isolation.projection import scoped as phase_scope
from .balanced_design import balanced

NEW={'amber':'silver','ivory':'yellow','indigo':'purple','circle':'diamond','triangle':'star','square':'oval','Module':'Parcel','module':'parcel','badge':'seal','copper':'granite','marble':'wool','velvet':'wheat'}
def cohort(seed,second=False,*,archive_A=False):
    # A11213 is the exact previously qualified, fully covered source fixture.
    # All fresh cohorts and B use source-only balanced transversal.
    rows,codes,p=design(seed) if archive_A else balanced(seed)
    req(set(Counter(r['answer']for r in rows if r['split']=='train').values())=={2}and len({r['answer']for r in rows if r['split']=='train'})==3,'complete native codebook coverage')
    tag='B'if second else 'A';res=[];cc={}
    for r in rows:
        t=r['prompt'];a=r['answer']
        if second:
            for x,y in NEW.items():t=t.replace(x,y)
            a=NEW[a]
        res.append(dict(r,key=tag+'-'+r['key'],prompt=t,answer=a));cc[t]=codes[r['prompt']]
    return res,cc,p
def run(seed,assets,out,order,second_mode):
    req(seed in (11213,11261,11273,11279) and order in ('AB','BA')and second_mode in ('bound','gram_sham','stock'),'bounded prospective source continual')
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    for f,h in ASSETS.items():req(sha256((assets/'data/gpt2'/f).read_bytes()).hexdigest()==h,'exact BPE')
    A,ac,ap=cohort(seed,archive_A=seed==11213);B,bc,bp=cohort(seed+10000,True);codes={**ac,**bc}
    cfg,shape,modules=PROFILES['fullwindow_bank'];core=Flat(assets,workers=1,cpu_threads=1,seed=seed,integration_config=cfg,cortical_shape=shape,speech_representation='coincidence',collect_telemetry=False)
    result=dict(seed=seed,order=order,second_mode=second_mode,source_A=ap,source_B=bp,cases_A=A,cases_B=B,stages={},native_gates_only=True,release_permitted=False);start=time.monotonic()
    def save():out.write_text(json.dumps(result,indent=2,allow_nan=False))
    try:
        core.spiking_language_loop.ensure_tokens(list(range(50257)));req(list(core.spiking_language_loop.token_ids)==list(range(50257)),'complete vocab');core.configure_online_learning(enabled=False)
        snap=core.export_runtime_state();pin=data_sha256(snap);ts=torch.random.get_rng_state().clone();ps=random.getstate();ns=np.random.get_state();result['pristine']=pin
        for r in (*A,*B):
            t=core.encode_text(r['answer']);q=core.encode_text(r['prompt']);req(len(t)==1 and t[0]not in q,'hidden one-token teacher')
        req(len({tuple(core.encode_text(r['prompt']))for r in (*A,*B)})==36,'36 distinct actual BPE sources')
        req(not {core.encode_text(r['answer'])[0]for r in A}&{core.encode_text(r['answer'])[0]for r in B},'disjoint lexical answer inventory')
        traces=[]
        with scoped(core,codes,'stock',None,traces,preflight=True):
            for r in (*A,*B):core.compute_clause_attractor_poles(r['prompt'])
        core.load_runtime_state(snap,remove_missing_attributes=True);torch.set_rng_state(ts);random.setstate(ps);np.random.set_state(ns);req(data_sha256(core.export_runtime_state())==pin,'exact initial owner rollback')
        cue=np.asarray([r['raw']for r in traces]);rotation,rank,dim=compile_sham(cue,seed+341);result['gram_rank']=rank;result['gram_dim']=dim
        tA,tB=(A,B)if order=='AB'else(B,A);cA,cB=(ac,bc)if order=='AB'else(bc,ac)
        def eval(rows,cc,mode):
            rec=[]
            with scoped(core,cc,mode,rotation,rec):
                p=run_native_generation_probe(core,[GenerationCase(r['key'],r['split'],r['prompt'],(r['answer'],))for r in rows],max_tokens=3,max_physical_ticks=5000,max_seconds=300.,release_adaptation=False)
            return p,rec
        def teach(rows,cc,mode,offset):
            rec=[];dose=[];training=[r for r in rows if r['split']=='train']
            with scoped(core,cc,mode,rotation,rec):
                for wave in range(3):
                    rng=np.random.default_rng(seed+offset+wave+500);schedule=[training[i]for i in rng.permutation(len(training))]+[training[i]for i in rng.permutation(len(training))]
                    pairs=[TokenizedDialogPair('blue18-observed-source',core.encode_text(r['prompt']),core.encode_text(r['answer']))for r in schedule]
                    t=int(core.chemistry.tick);r=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave+offset+1,training_modules=modules)
                    dose.append(dict(ticks=int(core.chemistry.tick)-t,W_path=float(r['spiking_readout_applied_delta_norm_sum'])))
            return dose,rec
        phase=[];S=result['stages']
        with phase_scope('phase_split',seed+291,phase):
            # Match A11213 prior (no B pre-rollout before A; evaluation rollback).
            S['pre_first'],S['pre_first_transport']=eval(tA,cA,'bound');save()
            S['first_dose'],S['first_train_transport']=teach(tA,cA,'bound',0);S['post_first'],S['post_first_transport']=eval(tA,cA,'bound');save()
            old={r['case_id']for r in S['post_first']['rows']if r['completed_correct']};train={r['key']for r in tA if r['split']=='train'}
            admitted=len(old)>=12 and train<=old;result['first_gate']=dict(qualified=admitted,n=len(old),all_train=train<=old,threshold=12);save()
            if admitted:
                S['pre_second'],S['pre_second_transport']=eval(tB,cB,second_mode)
                S['second_dose'],S['second_train_transport']=teach(tB,cB,second_mode,3)
                S['post_both_first'],S['post_both_first_transport']=eval(tA,cA,'bound')
                S['post_both_second'],S['post_both_second_transport']=eval(tB,cB,second_mode)
                kept={r['case_id']for r in S['post_both_first']['rows']if r['completed_correct']}
                new={r['case_id']for r in S['post_both_second']['rows']if r['completed_correct']}
                result['retention']=dict(old_correct=len(old),same_old_correct=len(old&kept),new_correct=len(new),strict=len(old&kept)==len(old)and len(new)>=12)
            else:result['retention']=dict(status='not tested: first source acquisition gate refused')
        result.update(status='complete',elapsed=time.monotonic()-start,phase_records=phase,actual_ticks=sum(v['physical_ticks']for k,v in S.items()if isinstance(v,dict)and 'physical_ticks'in v)+sum(r['ticks']for k,v in S.items()if k.endswith('_dose')for r in v));save()
    except BaseException as e:result.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--order',choices=('AB','BA'),required=True);p.add_argument('--second-mode',choices=('bound','gram_sham','stock'),required=True);a=p.parse_args();run(a.seed,a.assets,a.out,a.order,a.second_mode)
