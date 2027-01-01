"""Actual component experiment replaying measured HKB basal afferents.
Not a Flat execution or linguistic qualification; no new decoder or W.
The label is an offline chronological vs reversed second-wave control.
"""
from pathlib import Path
import argparse,base64,lzma,json,time,hashlib
import numpy as np
import torch
from ziwago.config import USNeuronCfg,USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.dendrite import DendriticTree
from ziwago.core.neuron import USNeuronPool
from ziwago.cortex.moe_cortex import CorticalSynapticMesh

T=8; BOUNDARY=4; IN=128; N=64; HALF=32
FIT=(13231,13237,13241);CAL=(13243,13247);HELD=(13253,13259,13261)
MODES=('static','temporal','permuted_temporal')
# Both static and temporal have identical 4*32 multiply/accumulate context
# construction and same 32-neuron apical gate; change only observed weighting.

def observed(folder):
    groups={}
    for path in sorted(folder.glob('*_raw.json.xz')):
        seed=int(path.name.split('_')[0])
        if seed not in FIT+CAL+HELD:continue
        raw=json.loads(lzma.decompress(path.read_bytes()))
        rows=[]
        for c in raw:
            cap=c['arms']['observe']['captures'][0]['final']
            if len(cap['frames'])!=8:raise ValueError('not full physical window')
            actual=np.zeros((T,2,64),dtype=np.float32);mask=np.zeros((T,2),dtype=bool)
            for d in cap['deliveries']:
                tick=d['tick']-cap['start']-1;z=d['zone']
                if not 0<=tick<T or not 0<=z<2 or mask[tick,z]:raise ValueError('foreign or duplicate slot')
                b=d['afferent'];payload=base64.b64decode(b['b64'],validate=True)
                if len(payload)!=b['bytes'] or hashlib.sha256(repr((b['dtype'],tuple(b['shape']))).encode()+payload).hexdigest()!=b['sha']:
                    raise ValueError('raw native afferent integrity')
                v=np.frombuffer(payload,dtype='<f4')
                if b['dtype']!='torch.float32' or v.size!=64 or not np.isfinite(v).all():raise ValueError('invalid native afferent')
                actual[tick,z]=v;mask[tick,z]=True
            if not mask.all():raise ValueError('this prospective archived panel requires all two-zone slots')
            # Future evidence shuffled only as a detached control; never
            # presented as a replay of past native physiology.
            reverse=actual.copy();reverse[4:]=reverse[4:][::-1]
            rows.append(np.stack([actual.reshape(T,IN),reverse.reshape(T,IN)]))
        groups[seed]=np.concatenate(rows,axis=0)
    if set(groups)!=set(FIT+CAL+HELD):raise ValueError('incomplete source-disjoint archive')
    return groups

def apical(first,mode,perm):
    # First REAL component wave only, same arithmetic width and magnitude.
    shape=first.shape
    if len(shape)!=3 or shape[1:]!=(4,HALF):raise ValueError('first wave shape')
    w=torch.tensor([.25,.25,.25,.25] if mode=='static' else [-.375,-.125,.125,.375],dtype=first.dtype)
    u=(first*w[None,:,None]).sum(1)
    if mode=='permuted_temporal':u=u[:,perm]
    norm=u.norm(dim=-1,keepdim=True)
    # Equal fixed norm for available candidates; zero signal remains explicit.
    direction=torch.where(norm>1e-8,u/norm.clamp_min(1e-8),torch.zeros_like(u))
    return -70.+30.*direction, norm[:,0]>1e-8

@torch.no_grad()
def simulate(x,seed,gain,mode,return_state=False):
    if mode not in MODES or len(x)%2 or x.shape[1:]!=(T,IN):raise ValueError('panel')
    n=len(x);X=torch.from_numpy(x.copy())
    if not torch.equal(X[0::2,:4],X[1::2,:4]):raise ValueError('nonmatched prefix')
    if not torch.allclose(X[0::2,4:].square().sum((1,2)),X[1::2,4:].square().sum((1,2)),rtol=1e-6,atol=1e-8):raise ValueError('unmatched input energy proxy')
    syn=GenesisSynapse(IN,HALF,USSynapseCfg(density=1.0,sign='exc'),seed=seed+11);syn.learning_enabled=False
    tree=DendriticTree(HALF,IN,n_branch=7,seed=seed+17);tree.center_basal_drive=True
    pool=USNeuronPool(N,USNeuronCfg(sigma=0.,background_poisson_hz=0.,stochastic=False));pool.reset_state(n)
    mesh=CorticalSynapticMesh(1,N,seed=seed+23)
    z=torch.zeros(n,N);spikes=z;neutral=torch.full((n,HALF),-70.);cue=neutral;avail=torch.zeros(n,dtype=torch.bool)
    perm=torch.randperm(HALF,generator=torch.Generator().manual_seed(seed+333))
    histories=[];branch=[];somatic=[];rasters=[];meshframes=[];plateaus=[]
    active_counts=[];start=time.perf_counter_ns()
    # All arms run the same actual component paths and clock. Gain is a
    # declared stimulus scaling, not actual Flat physical input amplitude.
    for tick in range(T):
        if tick==BOUNDARY:cue,avail=apical(torch.stack(histories,1),mode,perm)
        xt=X[:,tick]*gain
        g=syn.drive(xt);g=(g-g.mean(1,keepdim=True)).clamp_min(0)
        d=tree.step(xt,spikes[:,HALF:],apical_potential=cue)
        current=torch.cat([g,d],dim=1)*1.6
        spikes=pool.step(current,z,z).s
        o=mesh.integrate(spikes[None],torch.ones(1),None,tick)
        if tick<BOUNDARY:histories.append(g.clone())
        branch.append(tree.branch_v.clone());somatic.append(pool.v_s.clone())
        rasters.append(spikes.clone());meshframes.append(o.activity.clone());plateaus.append(tree.plateau.clone())
        active_counts.append(int(torch.count_nonzero((xt.abs()>1e-8).any(0))))
    B=torch.stack(branch,1);S=torch.stack(somatic,1);R=torch.stack(rasters,1);M=torch.stack(meshframes,1);P=torch.stack(plateaus,1)
    def contrast(t):
        delta=t[0::2,4:]-t[1::2,4:]
        d=delta.flatten(1).norm(dim=1)
        return dict(n=len(d),distinct=int((d>1e-7).sum()),mean_l2=float(d.mean()),max_l2=float(d.max()))
    def compact_contrast(t):
        d=(t[0::2]-t[1::2]).norm(dim=1)
        return dict(n=len(d),distinct=int((d>1e-7).sum()),mean_l2=float(d.mean()),max_l2=float(d.max()))
    def prefix_sha(t):
        import hashlib
        return hashlib.sha256(t[:,:4].contiguous().numpy().tobytes()).hexdigest()
    for t in (B,S,R,M,P):
        if not torch.equal(t[0::2,:4],t[1::2,:4]):raise RuntimeError('same within-arm physical prefix failed')
    # Exactly 64 coordinates per decoder candidate, not another decoder.
    # Native MESH events only. Same temporal bin arithmetic across arms.
    pooled=M[:,4:].mean(1)
    metrics=dict(n_sequences=n,n_pairs=n//2,component_sample_ticks=n*T,
                neural_cells=N,global_calls=T,dendrite_calls=T,mesh_calls=T,
                dense_global_nominal_macs=n*T*IN*HALF,
                dendrite_projection_nominal_macs=n*T*IN*7,
                nonzero_global_input_columns=active_counts,
                cue_available=int(avail.sum()),cue_norm_mean=float((cue+70.).norm(dim=1).mean()),
                spikes=int(torch.count_nonzero(R)),eventful=int((M.flatten(1).norm(dim=1)>0).sum()),
                spike_fraction=float((R!=0).float().mean()),mean_plateau=float((P>0).float().mean()),
                branch=contrast(B),soma=contrast(S),spike=contrast(R),mesh=contrast(M),
                compact=compact_contrast(pooled),
                compact_width=pooled.shape[-1],
                prefix_hashes=[prefix_sha(t) for t in (B,S,R,M,P)],wall_ms=(time.perf_counter_ns()-start)/1e6)
    return (metrics,dict(branch=B,soma=S,spike=R,mesh=M,plateau=P,compact=pooled)) if return_state else metrics

def main(folder):
    groups=observed(folder)
    fit=np.concatenate([groups[k] for k in FIT]);cal=np.concatenate([groups[k] for k in CAL])
    held={k:groups[k] for k in HELD};output=[]
    for seed in (14301,14303,14307,14309):
        # Gain search is on FIT only and shared across all arms. No held-based
        # tuning. Native-scale gain=1 separately retained, even if quiescent.
        gains=[]
        for g in (1.,4.,16.,64.):
            r=simulate(fit,seed,g,'static');gains.append(dict(gain=g,receipt=r))
        admissible=[a['gain'] for a in gains if .01<=a['receipt']['spike_fraction']<=.5 and a['receipt']['eventful']==a['receipt']['n_sequences']]
        selected=admissible[0] if admissible else None
        panels={}
        for g in sorted(set([1.]+([selected] if selected else []))):
            def panel(x):
                runs={m:simulate(x,seed,g,m,return_state=True) for m in MODES}
                a={m:v[0] for m,v in runs.items()}
                if len({tuple(v['prefix_hashes']) for v in a.values()})!=1:raise RuntimeError('pre-action component prefix differs')
                for m in MODES[1:]:
                    effects={}
                    for key,v in runs[m][1].items():
                        d=v-runs['static'][1][key]
                        if key!='compact':d=d[:,4:]
                        diff=d.flatten(1).norm(dim=1)
                        effects[key]=dict(n=len(diff),distinct=int((diff>1e-7).sum()),mean_l2=float(diff.mean()),max_l2=float(diff.max()))
                    a[m]['vs_static_causal_array_effect']=effects
                return a
            panels[str(g)]={'cal':panel(cal),'held':{str(k):panel(v) for k,v in held.items()}}
        output.append(dict(component_seed=seed,fit_sources=FIT,cal_sources=CAL,held_sources=HELD,
                           gain_fit=gains,selected_gain=selected,panels=panels))
    return dict(scope='actual component sample ticks driven by previous true afferents, no Flat ticks or semantic gain',
                clock_steps=8,fit_queries=len(fit)//2,cal_queries=len(cal)//2,
                held_queries=sum(len(v)//2 for v in held.values()),records=output)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);a.output.write_text(json.dumps(main(a.folder),indent=2,allow_nan=False))
