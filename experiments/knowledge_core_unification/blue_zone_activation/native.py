"""Fresh actual Flat CPU comparison. Same model, clock, initial state and
training schedule per arm. Candidate HKB resonance, not target token, enters
actual CA3 at common angle and norm. Source slot boundaries declared by
authoring fixture; no claimed autonomous parsing/production activation."""
import argparse,contextlib,json,random,time
from pathlib import Path
from functools import wraps
import numpy as np
import torch
from hashlib import sha256
from .geometry import Geometry,Reader,ARMS,unit
from .benchmark import make_core,corpus,OBJECTS,RELATIONS,CONTEXTS,WORDS
from ..blue_wave17_hypergraph.native_candidate import req,data_sha256,GenerationCase,run_native_generation_probe,TokenizedDialogPair,hasharray
from ..blue_wave17_native_policy.native_profiles import PROFILES
from ..blue_wave17_phase_isolation.projection import scoped as phase_scope
from ..blue_distributed_tangent.gram_sham import interact
GAIN=.22
WIDTH=512
K=3
def prompt(r,form):
    a,b,c=r['key'];o=OBJECTS[a];v=RELATIONS[b];s=CONTEXTS[c]
    return (f'Module {o} performs {v} in {s}. Report the badge.' if form==0 else f'In {s}, report the badge for {o} performing {v}.')
@contextlib.contextmanager
def scoped(core,reader,frames,basis,log,timing,policy='adaptive'):
    C=type(core);R=type(core.dendritic_plateau_readout)
    cl0=C.compute_clause_attractor_poles;clean0=R.clean_up_stimulus_in_ca3_attractor;tick0=C._single_tick_cortical_step
    stack=[]
    @wraps(cl0)
    def clause(self,p,*a,**kw):
        if self is not core or p.strip() not in frames:return cl0(self,p,*a,**kw)
        stack.append((p.strip(),frames[p.strip()]))
        try:return cl0(self,p,*a,**kw)
        finally:stack.pop()
    @wraps(clean0)
    def clean(self,q,*a,**kw):
        if self is not core.dendritic_plateau_readout or not stack:return clean0(self,q,*a,**kw)
        p,frame=stack[-1];pin=frame.digest
        raw=q.detach().cpu().contiguous().numpy().reshape(64).astype(float)
        # Native chemistry inputs are measured, not overwritten.
        atp=float(core.chemistry.zone_atp.mean());ado=float(core.chemistry.zone_ado.mean())
        start=time.perf_counter_ns()
        res,idx,g=reader.read(frame,K,energy=atp,ado=ado,policy=policy)
        z=res.ravel()@basis
        if np.linalg.norm(z)<=1e-12:raise RuntimeError('zero candidate resonance')
        y=interact(raw,unit(z),GAIN)
        timing['reader_ns'].append(time.perf_counter_ns()-start)
        req(pin==frame.digest,'read does not mutate h')
        out=clean0(self,torch.as_tensor(y,dtype=q.dtype,device=q.device),*a,**kw)
        log.append(dict(prompt=p,frame=pin,raw=hasharray(raw),presented=hasharray(y),ca3=hasharray(out[0].detach().cpu().numpy()),idx=int(getattr(self,'last_top_pole_idx',-1)),atp=atp,ado=ado,pages=idx.tolist(),g=g.tolist(),resonance=res.tolist(),norm_delta=float(abs(np.linalg.norm(raw)-np.linalg.norm(y))),cos=float(unit(raw)@unit(y))))
        return out
    @wraps(tick0)
    def tick(self,*a,**kw):
        if self is not core:return tick0(self,*a,**kw)
        before=int(self.chemistry.tick);start=time.perf_counter_ns()
        o=tick0(self,*a,**kw);elapsed=time.perf_counter_ns()-start
        delta=int(self.chemistry.tick)-before
        if delta>0:timing['physical_ns'].append(elapsed);timing['physical_ticks'].append(delta)
        return o
    C.compute_clause_attractor_poles=clause;R.clean_up_stimulus_in_ca3_attractor=clean;C._single_tick_cortical_step=tick
    try:yield
    finally:C.compute_clause_attractor_poles=cl0;R.clean_up_stimulus_in_ca3_attractor=clean0;C._single_tick_cortical_step=tick0

def run(seed,assets,out):
    core=make_core(seed,assets);geo=Geometry(seed+12150)
    rows,prov=corpus(core,seed,'conditional')
    rng=np.random.default_rng(seed+781);words=tuple(rng.permutation(WORDS))
    # Exact same observed source law for all arms, independent arbitrary
    # lexical classroom mapping, never admitted to the candidate reader.
    basis=np.linalg.qr(np.random.default_rng(seed+392).normal(size=(64,24)))[0].T
    cfg,shape,modules=PROFILES['fullwindow_bank']
    def selection(stage,split,n):
        return [r for y in range(3) for r in sorted([r for r in rows if r['stage']==stage and r['split']==split and r['y']==y],key=lambda r:r['key'])[:n]]
    a_train=selection('A','fit',6);b_train=selection('B','fit',4)
    a_held=selection('A','held',6);b_held=selection('B','held',4)
    req(len(a_train)==18 and len(b_train)==12 and len(a_held)==18 and len(b_held)>=6,'balanced minimum')
    casesA=[GenerationCase('A-old-'+str(r['key']),'fit_rephrase',prompt(r,1),(words[r['y']],))for r in a_train]+[GenerationCase('A-novel-'+str(r['key']),'novel_combo',prompt(r,1),(words[r['y']],))for r in a_held]
    casesB=[GenerationCase('B-old-'+str(r['key']),'fit_rephrase_B',prompt(r,1),(words[r['y']],))for r in b_train]+[GenerationCase('B-novel-'+str(r['key']),'novel_combo_B',prompt(r,1),(words[r['y']],))for r in b_held]
    d=dict(seed=seed,status='preflight',source=prov,words=words,arms={},width=WIDTH,k=K,shape=shape,full_vocab=50257,scope='native_expression_via_candidate_hkb_resonances_no_runtime_edit')
    def save():
        t=out.with_suffix('.tmp');t.write_text(json.dumps(d,allow_nan=False));t.replace(out)
    save()
    try:
        core.spiking_language_loop.ensure_tokens(list(range(50257)));req(list(core.spiking_language_loop.token_ids)==list(range(50257)),'complete native vocabulary')
        core.configure_online_learning(enabled=False)
        # Populate exact input cache identically for all arms before snapshot.
        for r in a_train+b_train+a_held+b_held:
            for form in (0,1):
                ids=core.encode_text(prompt(r,form));target=core.encode_text(words[r['y']])
                req(len(target)==1 and target[0] not in ids,'teacher token absent')
                for i in ids:core.get_vec64(i)
        snap=core.export_runtime_state();pin=data_sha256(snap);tstate=torch.random.get_rng_state().clone();py=random.getstate();npr=np.random.get_state()
        def restore():
            core.load_runtime_state(snap,remove_missing_attributes=True,_transactional=False)
            torch.random.set_rng_state(tstate);random.setstate(py);np.random.set_state(npr)
            req(data_sha256(core.export_runtime_state())==pin,'same initial owner and clock')
        d.update(initial_pin=pin,status='running');save()
        for mode in ARMS:
            restore()
            fr={tuple(r['key']):geo.frame(r['roles'],mode) for r in rows}
            frames={prompt(r,form):fr[tuple(r['key'])] for r in rows for form in (0,1)}
            def reader(stage):
                fit=[r for r in rows if r['split']=='fit' and (stage=='B' or r['stage']=='A')]
                cal=[r for r in rows if r['split']=='cal' and (stage=='B' or r['stage']=='A')]
                return Reader.fit(geo,mode,WIDTH,[fr[tuple(r['key'])]for r in fit],np.array([r['y']for r in fit]),[fr[tuple(r['key'])]for r in cal],np.array([r['y']for r in cal]))
            ar=dict(status='training_A',stages={});d['arms'][mode]=ar;save()
            for stage,train,cases,waves in [('A',a_train,casesA,2),('B',b_train,casesA+casesB,1)]:
                rd=reader(stage);logs=[];timing={'reader_ns':[],'physical_ns':[],'physical_ticks':[]}
                rec=dict(status='training',train_ticks=0,weights=[],operator_bytes=rd.nbytes);ar['stages'][stage]=rec
                tick=int(core.chemistry.tick)
                with phase_scope('phase_split',seed+291,[]):
                    with scoped(core,rd,frames,basis,logs,timing):
                        for wave in range(waves):
                            rr=np.random.default_rng(seed+500+wave+(100 if stage=='B' else 0))
                            schedule=[train[i]for _ in range(2)for i in rr.permutation(len(train))]
                            pairs=[TokenizedDialogPair('blue-zone-source',core.encode_text(prompt(r,0)),core.encode_text(words[r['y']]))for r in schedule]
                            w=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave+(3 if stage=='B' else 1),training_modules=modules)
                            rec['weights'].append({k:v for k,v in w.items()if isinstance(v,(int,float)) and ('delta_norm' in k or 'spiking_updates' in k)})
                            rec['train_ticks']=int(core.chemistry.tick)-tick;save();print(seed,mode,stage,'wave',wave,rec['train_ticks'],flush=True)
                        # Verify every lesson had a real geometry path before eval.
                        rec['train_routed']=len(logs);rec['train_unique']=len(set(x['prompt']for x in logs))
                        req(set(prompt(r,0)for r in train)<=set(x['prompt']for x in logs),'every observed training prompt reached actual CA3')
                        learned=data_sha256(core.export_runtime_state());rec['learned_pin']=learned
                        before=len(logs);nread=len(timing['reader_ns']);ntick=len(timing['physical_ns'])
                        post=run_native_generation_probe(core,cases,max_tokens=3,max_physical_ticks=10000,max_seconds=420.,release_adaptation=False)
                        req(data_sha256(core.export_runtime_state())==learned,'frozen actual owner eval')
                        rec['evaluation']=post;rec['train_transport']=logs[:before];rec['eval_transport']=logs[before:]
                        rec['eval_reader_us']=float(np.median(timing['reader_ns'][nread:])/1000) if len(timing['reader_ns'])>nread else None
                        durations=np.array(timing['physical_ns'][ntick:]);counts=np.array(timing['physical_ticks'][ntick:])
                        rec['eval_timed_ticks']=int(counts.sum()) if len(counts) else 0
                        rec['eval_physical_ms']=float(np.median(durations/counts)/1e6) if len(counts) else None
                        rec['eval_physical_total_ms']=float(durations.sum()/1e6)
                        rec['train_timed_ticks']=sum(timing['physical_ticks'][:ntick]);rec['train_reader_count']=nread
                rec['status']='complete';save();print(seed,mode,stage,'eval',post['completed_correct'],post['physical_ticks'],flush=True)
            ar['status']='complete';save()
        d['status']='complete';restore();d['restored_exact']=True;save()
    except BaseException as e:
        d.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.seed,a.assets,a.out)
