"""Causal local hold/release, no new conductance over a completed window.
Same physical ticks and afferents; buffer is ephemeral, not HKB or decoder.
A fixed and a permuted-history control use same conditional total hold.
"""
from pathlib import Path
import argparse,json,time
import torch,numpy as np
from component_apical import observed,FIT,CAL,HELD,T,IN,N,HALF
from ziwago.config import USNeuronCfg,USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.dendrite import DendriticTree
from ziwago.core.neuron import USNeuronPool
from ziwago.cortex.moe_cortex import CorticalSynapticMesh
MODES=('stock','fixed','adaptive','sham')
CAP=.35

def allocate(x,previous,perm,mode):
    if mode not in MODES or x.shape!=previous.shape or x.ndim!=2 or not torch.isfinite(x).all() or not torch.isfinite(previous).all() or (x<0).any() or (previous<0).any():raise ValueError('drive')
    if not torch.equal(perm.sort().values,torch.arange(x.shape[-1],device=x.device)):raise ValueError('perm')
    # Absolute same per-row holding mass for fixed/adaptive/sham on the same
    # state, selected before applying candidate; bounds per cell 0..CAP*x.
    novelty=(x-previous).abs()/(x+previous).clamp_min(1e-8)
    q=novelty if mode=='adaptive' else novelty[:,perm] if mode=='sham' else torch.ones_like(x)
    # A two-pass convex mixture preserving hold mass and positive cap.
    center=(q*x).sum(-1,keepdim=True)/x.sum(-1,keepdim=True).clamp_min(1e-8)
    f=(.5+.45*(q-center))*CAP
    h=x*f if mode!='stock' else torch.zeros_like(x)
    return h

@torch.no_grad()
def run(x,seed,tone,mode):
    n=len(x);X=torch.from_numpy(x.copy());syn=GenesisSynapse(IN,HALF,USSynapseCfg(density=1.,sign='exc'),seed=seed+11);syn.learning_enabled=False
    tree=DendriticTree(HALF,IN,n_branch=7,seed=seed+17);tree.center_basal_drive=True
    pool=USNeuronPool(N,USNeuronCfg(sigma=0.,background_poisson_hz=0.,stochastic=False));pool.reset_state(n);mesh=CorticalSynapticMesh(1,N,seed=seed+23)
    perm=torch.randperm(HALF,generator=torch.Generator().manual_seed(seed+333));z=torch.zeros(n,N);spikes=z;stash=torch.zeros(n,HALF);prev=stash
    data={k:[] for k in ('branch','soma','margin','spike','mesh','raw','local','hold')};start=time.perf_counter_ns()
    for t in range(T):
        base=X[:,t];g=syn.drive(base).clamp_min(0)*4.;raw=tree.step(base,spikes[:,HALF:],apical_potential=pool.v_a[:,HALF:]);hold=allocate(raw,prev,perm,mode) if 4<=t<T-1 else torch.zeros_like(raw)
        applied=raw-hold+stash;stash=hold;prev=raw
        out=pool.step(torch.cat((g,applied),dim=1),z,z,i_ext=torch.full_like(z,tone));spikes=out.s;frame=mesh.integrate(spikes[None],torch.ones(1),None,t)
        for k,v in dict(branch=tree.branch_v,soma=out.v_s_pre_reset,margin=out.v_s_pre_reset-out.theta_eff,spike=spikes,mesh=frame.activity,raw=raw,local=applied,hold=hold).items():data[k].append(v.clone())
    a={k:torch.stack(v,1) for k,v in data.items()};a['compact']=a['mesh'][:,-1];raw,local=a['raw'],a['local'];err=(raw.sum(1)-local.sum(1)).abs().max().item();assert err<1e-5 and (local>=0).all() and not stash.any()
    def contrast(v):
        q=v[0::2]-v[1::2];q=q[:,4:] if q.ndim>=3 else q;q=q.flatten(1).norm(dim=1);return dict(n=len(q),distinct=int((q>1e-7).sum()),mean_l2=float(q.mean()))
    m=dict(pairs=n//2,component_sample_ticks=n*T,wall_ms=(time.perf_counter_ns()-start)/1e6,spikes=int(torch.count_nonzero(a['spike'])),eventful=int((a['mesh'].flatten(1).norm(dim=-1)>0).sum()),mass_error=err,held_conductance=float(a['hold'].sum()),contrast={k:contrast(v) for k,v in a.items()})
    return m,a

def panel(x,seed,tone):
    rs={m:run(x,seed,tone,m) for m in MODES};base=rs['stock'][1]
    for m,(v,a) in rs.items():
        if any(not torch.equal(p[:,:4],base[k][:,:4]) for k,p in a.items() if k!='compact'):raise RuntimeError('prefix parity')
        v['raw_vs_stock_max']=float((a['raw'].sum(1)-base['raw'].sum(1)).abs().max());v['vs_stock']={k:int(((p-base[k])[:,4:] if p.ndim>=3 else p-base[k]).flatten(1).norm(dim=1).gt(1e-7).sum()) for k,p in a.items()}
    return {m:r[0] for m,r in rs.items()}

def main(folder):
    groups=observed(folder);fit=np.concatenate([groups[k] for k in FIT]);cal=np.concatenate([groups[k] for k in CAL]);out=[]
    for seed in (15401,15403,15407,15409):
        # Fixed registered tones: previous work only FIT-selected 4.0, now
        # shared with all arms, plus native reference 1.5. No held selection.
        rows={str(t):dict(fit=panel(fit,seed,t),cal=panel(cal,seed,t),held={str(k):panel(groups[k],seed,t) for k in HELD}) for t in (1.5,4.)};out.append(dict(seed=seed,records=rows))
    return dict(scope='component-only causal local mass-conserving temporal delay; original afferent amplitudes, fixed tonic challenge',cap=CAP,records=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);a.output.write_text(json.dumps(main(a.folder),indent=2,allow_nan=False))
