"""Matched two-path real-component A/B/C proxy. Not Flat, no native language claims.
Uses actual GenesisSynapse, seven-branch DendriticTree, USNeuronPool, CorticalSynapticMesh.
Four states from authored independent HKB and context source; training only on FIT, gate CAL.
"""
import argparse,json,time
import numpy as np
import torch
from ziwago.config import USNeuronCfg,USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.dendrite import DendriticTree
from ziwago.core.neuron import USNeuronPool
from ziwago.cortex.moe_cortex import CorticalSynapticMesh

T=16; WIDTH=64; IN=128; N=64; HALF=32

def data(seed,n,templates,shift=False):
    rng=np.random.default_rng(seed);a=rng.integers(0,4,n);b=rng.integers(0,4,n);hard=rng.random(n)<.5
    # Context denotes whether relation applies. Observations imperfect/noisy.
    h=np.clip(templates[0,a]+rng.normal(0,.15 if not shift else .30,(n,WIDTH)),0,1.5)
    c=np.clip(templates[1,b]+rng.normal(0,.15 if not shift else .30,(n,WIDTH)),0,1.5)
    # Observable context marker, not answer; same distribution held.
    c[:,:8]=np.clip(hard[:,None].astype(float)*.8 + rng.normal(0,.15,(n,8)),0,1.5)
    y=np.where(hard,(a+b)%4,a)
    diagnostics=np.column_stack([np.ones(n),c[:,:8].mean(1),h.std(1),c.std(1),np.sum(h*c,1)/(np.linalg.norm(h,axis=1)*np.linalg.norm(c,axis=1)+1e-12)])
    return h.astype(np.float32),c.astype(np.float32),y,hard,diagnostics

def physiology(h,c,seed,special):
    # Same 128-input / 32-output dense synaptic projection and 7-branch tree in all arms.
    # A keeps each source intact, B supplies both separately in the same vector, C chooses A/B from CAL.
    n=len(h)
    h=(h/np.maximum(np.linalg.norm(h,axis=1,keepdims=True),1e-8)*np.float32(np.sqrt(24))).astype(np.float32)
    c=(c/np.maximum(np.linalg.norm(c,axis=1,keepdims=True),1e-8)*np.float32(np.sqrt(24))).astype(np.float32)
    full=(np.concatenate([h,c],axis=1)/np.float32(np.sqrt(2.0))).astype(np.float32)
    gx=full.copy();dx=full.copy()
    gx[special]=np.concatenate([h[special],np.zeros_like(c[special])],axis=1)
    dx[special]=np.concatenate([np.zeros_like(h[special]),c[special]],axis=1)
    if not (np.allclose(np.linalg.norm(gx,axis=1),np.sqrt(24),atol=2e-6) and np.allclose(np.linalg.norm(dx,axis=1),np.sqrt(24),atol=2e-6)):raise RuntimeError("norm mismatch")
    syn=GenesisSynapse(IN,HALF,USSynapseCfg(density=1.0,sign='exc'),seed=seed+11)
    syn.learning_enabled=False
    tree=DendriticTree(HALF,IN,n_branch=7,seed=seed+17);tree.center_basal_drive=True
    pool=USNeuronPool(N,USNeuronCfg(sigma=0.,background_poisson_hz=0.));pool.reset_state(n)
    mesh=CorticalSynapticMesh(1,N,seed=seed+23)
    gs=torch.from_numpy(gx);ds=torch.from_numpy(dx);z=torch.zeros(n,N);spikes=z;frames=[];spike_count=0;lat=time.perf_counter_ns()
    # The 64/128 active global columns exceed GenesisSynapse's 35% sparse threshold.
    # No conditional branch is skipped; actual kernel path and dense products counted separately from wall time.
    glob_active=int(torch.count_nonzero((gs.abs()>1e-8).any(0)))
    for tick in range(T):
        g=syn.drive(gs);g=(g-g.mean(1,keepdim=True)).clamp_min(0)
        d=tree.step(ds,spikes[:,HALF:]);current=torch.cat([g,d],dim=1)*1.6
        spikes=pool.step(current,z,z).s;spike_count+=int(torch.count_nonzero(spikes))
        o=mesh.integrate(spikes[None],torch.ones(1),None,tick)
        frames.append(o.activity.detach().clone())
    a=torch.stack(frames,dim=1);bins=a.reshape(n,4,T//4,N).mean(2).reshape(n,-1)
    return bins.numpy(),dict(component_clock_steps=T,component_sample_ticks=n*T,neurons=N,synapse_calls=T,dendrite_calls=T,mesh_calls=T,dense_synapse_macs=n*T*IN*HALF,global_active_columns=glob_active,spikes=spike_count,window_ns=time.perf_counter_ns()-lat)

def fit(X,y):
    X=np.column_stack([X,np.ones(len(X))]);return np.linalg.solve(X.T@X+np.eye(X.shape[1])*.1,X.T@np.eye(4)[y])
def pred(X,W):return np.argmax(np.column_stack([X,np.ones(len(X))])@W,axis=1)

def run(seed):
    rng=np.random.default_rng(seed);templates=np.zeros((2,4,WIDTH))
    for x in templates.reshape(-1,WIDTH):x[rng.choice(WIDTH,24,False)]=1
    fi=data(seed+100,192,templates);ca=data(seed+200,128,templates);he=data(seed+300,256,templates,True)
    comp={};weights={};records={}
    for name,special in [('A_specialized',True),('B_unified',False)]:
        X,w=physiology(fi[0],fi[1],seed,np.full(len(fi[2]),special)); W=fit(X,fi[2]);weights[name]=W
        C,v=physiology(ca[0],ca[1],seed,np.full(len(ca[2]),special));comp[name]=pred(C,W)==ca[2]
        records[name]={'train':w,'cal':v}
    # Gate chooses expected advantage of specialization from observed CAL outcomes;
    # calibration is independent of held, no answer in inference. Fit gate once,
    # then all arms evaluate same features and gate so policy parameters equal.
    delta=comp['A_specialized'].astype(float)-comp['B_unified'].astype(float)
    X=ca[4];gate=np.linalg.solve(X.T@X+np.eye(X.shape[1])*.5,X.T@delta)
    gatefit=fi[4]@gate>0;gateheld=he[4]@gate>0
    # Strong single-observable rule: choose sign and threshold strictly on CAL.
    # This may discover the authored context marker without a multi-feature gate.
    options=[(d,t) for d in (-1,1) for t in np.linspace(-.1,1.1,13)]
    rd,rt=max(options,key=lambda o: (float(np.sum(delta*(o[0]*(ca[4][:,1]-o[1])>0))),-abs(o[1]-.5)))
    rulefit=rd*(fi[4][:,1]-rt)>0;ruleheld=rd*(he[4][:,1]-rt)>0
    # Seed-fixed random assignment with same held marginal number of specialized routes.
    rng2=np.random.default_rng(seed+777);permuted=gateheld[rng2.permutation(len(gateheld))]
    decisions={'A_specialized':(np.ones(len(fi[2]),bool),np.ones(len(he[2]),bool)), 'B_unified':(np.zeros(len(fi[2]),bool),np.zeros(len(he[2]),bool)), 'C_adaptive':(gatefit,gateheld), 'CAL_context_rule':(rulefit,ruleheld), 'matched_route_sham':(gatefit[rng2.permutation(len(gatefit))],permuted)}
    out={}
    for name,(tf,hf) in decisions.items():
        if name in weights:W=weights[name];train=records[name]['train']
        else:
            X,train=physiology(fi[0],fi[1],seed,tf);W=fit(X,fi[2])
        # Execute actual event path again using one selected route per case, not averaging or voting.
        A,held=physiology(he[0],he[1],seed,hf);y=he[2];p=pred(A,W);event=np.linalg.norm(A,axis=1)>1e-8;good=(p==y)&event
        out[name]=dict(correct=int(good.sum()),simple=int(good[~he[3]].sum()),complex=int(good[he[3]].sum()),eventful=int(event.sum()),specialized=int(hf.sum()),n=len(y),simple_n=int((~he[3]).sum()),complex_n=int(he[3].sum()),train=train,held=held,fitted_readout_parameters=W.size,gate_parameters=gate.size)
    return dict(seed=seed,scope='actual components only, not Flat native ticks or full-vocabulary learning',gate_cal_fit_gain=float(delta.mean()),cal_context_rule=[int(rd),float(rt)],cal_A=int(comp['A_specialized'].sum()),cal_B=int(comp['B_unified'].sum()),arms=out)
if __name__=='__main__':
    torch.set_num_threads(1);p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[13131,13137,13139,13141]);a=p.parse_args();print(json.dumps([run(s) for s in a.seeds],indent=2))
