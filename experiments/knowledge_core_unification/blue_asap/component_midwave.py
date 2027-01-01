"""Actual component hybrid: primary unified 8 steps, route choice for next 8
from already measured native component activity, before any decoder invocation.
All arms execute same 16 component steps (not Flat organism physical ticks).
"""
import argparse,json,time,hashlib
import numpy as np
import torch
from ziwago.config import USNeuronCfg,USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.dendrite import DendriticTree
from ziwago.core.neuron import USNeuronPool
from ziwago.cortex.moe_cortex import CorticalSynapticMesh
try: from .component_architecture import data,fit,pred,T,WIDTH,IN,N,HALF
except ImportError: from component_architecture import data,fit,pred,T,WIDTH,IN,N,HALF

def digest(x):return hashlib.sha256(np.ascontiguousarray(x,dtype=np.float32).tobytes()).hexdigest()

def phys(h,c,diagnostics,seed,method,gate=None,route=None,rule=None):
    n=len(h);h=(h/np.maximum(np.linalg.norm(h,axis=1,keepdims=True),1e-8)*np.float32(np.sqrt(24))).astype(np.float32);c=(c/np.maximum(np.linalg.norm(c,axis=1,keepdims=True),1e-8)*np.float32(np.sqrt(24))).astype(np.float32)
    full=(np.concatenate([h,c],axis=1)/np.float32(np.sqrt(2))).astype(np.float32);G=np.concatenate([h,np.zeros_like(c)],axis=1);D=np.concatenate([np.zeros_like(h),c],axis=1)
    assert all(np.allclose(np.linalg.norm(v,axis=1),np.sqrt(24),atol=2e-6) for v in (full,G,D))
    syn=GenesisSynapse(IN,HALF,USSynapseCfg(density=1.,sign='exc'),seed=seed+11);syn.learning_enabled=False
    tree=DendriticTree(HALF,IN,n_branch=7,seed=seed+17);tree.center_basal_drive=True
    pool=USNeuronPool(N,USNeuronCfg(sigma=0.,background_poisson_hz=0.));pool.reset_state(n)
    mesh=CorticalSynapticMesh(1,N,seed=seed+23);zero=torch.zeros(n,N);spikes=zero;frames=[];observed=[];counts=[];prehash=None;F=None;selected=None;totalspikes=0;t0=time.perf_counter_ns()
    gx=G if method=='A' else full;dx=D if method=='A' else full
    for tick in range(T):
        if tick==T//2:
            prefix=torch.stack(observed,dim=1).numpy();rates=np.stack(counts,1)
            # Measured component activity, before classification and no truth.
            F=np.column_stack([diagnostics,prefix[:,:,:HALF].mean((1,2)),prefix[:,:,HALF:].mean((1,2)),np.abs(prefix[:,-1]-prefix[:,0]).mean(1),rates.mean(1),rates.std(1)])
            prehash=digest(prefix)
            # Same gate arithmetic in all arms when fitted gate supplied; fixed arms ignore it.
            scores=F@gate if gate is not None else np.zeros(n)
            if method in ('A','UA'):selected=np.ones(n,dtype=bool)
            elif method=='B':selected=np.zeros(n,dtype=bool)
            elif method=='adaptive':selected=scores>0
            elif method=='rule':selected=rule[0]*(diagnostics[:,1]-rule[1])>0
            elif method=='sham':selected=np.asarray(route,dtype=bool)
            else:raise ValueError(method)
            gx=full.copy();dx=full.copy();gx[selected]=G[selected];dx[selected]=D[selected]
        xt=torch.from_numpy(gx);dt=torch.from_numpy(dx)
        # Both masks have at least 64/128 active columns in the executed batch.
        if int((xt.abs()>1e-8).any(0).sum())<45:raise RuntimeError('unmatched sparse drive')
        g=syn.drive(xt);g=(g-g.mean(1,keepdim=True)).clamp_min(0);d=tree.step(dt,spikes[:,HALF:]);spikes=pool.step(torch.cat([g,d],dim=1)*1.6,zero,zero).s;totalspikes+=int(torch.count_nonzero(spikes))
        state=mesh.integrate(spikes[None],torch.ones(1),None,tick);frames.append(state.activity.detach().clone())
        if tick<T//2:observed.append(state.activity.detach().clone());counts.append(torch.count_nonzero(spikes,dim=1).numpy())
    x=torch.stack(frames,dim=1).reshape(n,4,T//4,N).mean(2).reshape(n,-1).numpy()
    return x,F,selected,dict(prefix_sha=prehash,component_clock_steps=T,component_sample_ticks=n*T,neurons=N,synapse_calls=T,dendrite_calls=T,mesh_calls=T,dense_synapse_macs=n*T*IN*HALF,spikes=totalspikes,elapsed_ns=time.perf_counter_ns()-t0)

def run(seed):
    rng=np.random.default_rng(seed);templates=np.zeros((2,4,WIDTH))
    for x in templates.reshape(-1,WIDTH):x[rng.choice(WIDTH,24,False)]=1
    fi=data(seed+100,192,templates);ca=data(seed+200,128,templates);he=data(seed+300,256,templates,True)
    models={};cal={};train_records={}
    for mode in ('A','B','UA'):
        X,F,sel,rec=phys(fi[0],fi[1],fi[4],seed,mode);models[mode]=fit(X,fi[2]);train_records[mode]=rec
        X,F,sel,rec=phys(ca[0],ca[1],ca[4],seed,mode);cal[mode]=(pred(X,models[mode])==ca[2],F,rec)
    if cal['B'][2]['prefix_sha']!=cal['UA'][2]['prefix_sha'] or not np.array_equal(cal['B'][1],cal['UA'][1]):raise RuntimeError('first physical state not same')
    delta=cal['UA'][0].astype(float)-cal['B'][0].astype(float);F=cal['B'][1];gate=np.linalg.solve(F.T@F+np.eye(F.shape[1])*.5,F.T@delta)
    options=[(d,t) for d in (-1,1) for t in np.linspace(-.1,1.1,13)];rule=max(options,key=lambda o:(float(np.sum(delta*(o[0]*(ca[4][:,1]-o[1])>0))),-abs(o[1]-.5)))
    # Fit single decoder for adaptive and rule trajectories, not a vote of two output heads.
    fin={};trial={};rng2=np.random.default_rng(seed+777)
    for mode in ('adaptive','rule'):
        X,_,sel,rec=phys(fi[0],fi[1],fi[4],seed,mode,gate=gate,rule=rule);models[mode]=fit(X,fi[2]);train_records[mode]=rec;fin[mode]=sel
    for mode in ('A','B','UA','adaptive','rule'):
        X,_,sel,rec=phys(he[0],he[1],he[4],seed,mode,gate=gate,rule=rule);trial[mode]=(X,sel,rec)
    # Matched route marginal, assignments permuted without inspecting held labels.
    tf=fin['adaptive'][rng2.permutation(len(fin['adaptive']))];hf=trial['adaptive'][1][rng2.permutation(len(he[2]))]
    X,_,_,rec=phys(fi[0],fi[1],fi[4],seed,'sham',gate=gate,route=tf);models['sham']=fit(X,fi[2]);train_records['sham']=rec
    X,_,sel,rec=phys(he[0],he[1],he[4],seed,'sham',gate=gate,route=hf);trial['sham']=(X,sel,rec)
    if len({trial[k][2]['prefix_sha'] for k in ('B','UA','adaptive','rule','sham')})!=1:raise RuntimeError('nonmatched unified prefix')
    if int(trial['adaptive'][1].sum())!=int(trial['sham'][1].sum()):raise RuntimeError('unmatched route frequency')
    out={};y=he[2];hard=he[3]
    for mode,(X,sel,rec) in trial.items():
        event=np.linalg.norm(X,axis=1)>1e-8;good=(pred(X,models[mode])==y)&event
        out[mode]=dict(correct=int(good.sum()),simple=int(good[~hard].sum()),complex=int(good[hard].sum()),n=len(y),simple_n=int((~hard).sum()),complex_n=int(hard.sum()),eventful=int(event.sum()),specialized=int(sel.sum()),fitted_readout_parameters=models[mode].size,gate_parameters=gate.size,train=train_records[mode],held=rec)
    return dict(seed=seed,scope='actual component midwave; no Flat native language or chemistry',cal_B=int(cal['B'][0].sum()),cal_UA=int(cal['UA'][0].sum()),cal_rule=rule,common_unified_prefix=True,arms=out)
if __name__=='__main__':
    torch.set_num_threads(1);p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[13151,13153,13157,13159]);a=p.parse_args();print(json.dumps([run(s) for s in a.seeds],indent=2))
