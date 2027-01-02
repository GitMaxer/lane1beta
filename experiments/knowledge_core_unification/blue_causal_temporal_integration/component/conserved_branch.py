"""Conserved local dendro-somatic redistribution, detached component experiment.
Inputs are exact measured basal afferents from Blue's previous native archive;
reverse suffix is an offline counterfactual, not a native Flat execution.
No extra excitatory conductance, no changes to learned weights or vocabulary.
"""
from pathlib import Path
import argparse,json,time
import torch
import numpy as np
from component_apical import observed,FIT,CAL,HELD,T,IN,N,HALF
from ziwago.config import USNeuronCfg,USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.dendrite import DendriticTree
from ziwago.core.neuron import USNeuronPool
from ziwago.cortex.moe_cortex import CorticalSynapticMesh

MODES=('stock','static','temporal','permuted')
CAP=.15

def unit(v):
    v=v-v.mean(-1,keepdim=True)
    n=v.norm(dim=-1,keepdim=True)
    return torch.where(n>1e-8,v/n.clamp_min(1e-8),torch.zeros_like(v)),n

@torch.no_grad()
def redistribute(current,history,perm,mode):
    """One fixed budget across all possible directions for the same state.
    Only past observed dendritic drives, no target. Nonnegative, mass-preserving.
    Abstain if any comparison direction unavailable. Actual subsequent states
    can differ; per-tick compensation is matched conditional on each state.
    """
    if mode not in MODES or history.ndim!=3 or current.ndim!=2 or history.shape[0]!=len(current) or history.shape[-1]!=current.shape[-1] or history.shape[1]<2:raise ValueError('shape or mode')
    if not torch.isfinite(current).all() or not torch.isfinite(history).all() or (current<0).any():raise ValueError('nonfinite or negative conductance')
    if not torch.equal(perm.sort().values,torch.arange(current.shape[1],device=current.device)):raise ValueError('permutation')
    weights=torch.linspace(-1,1,history.shape[1],device=current.device,dtype=current.dtype)
    m=history.mean(1);s=(history*weights[None,:,None]).mean(1)
    dirs=[];valid=[]
    for v in (m,s,s[:,perm]):
        u,n=unit(v);dirs.append(u);valid.append(n>1e-8)
    D=torch.stack(dirs,1)
    # The worst negative component among all valid directions defines the
    # common feasible cap, so no direction can buy extra excitation.
    all_neg=(-D).clamp_min(0).amax(1)
    safe=torch.where(all_neg>1e-8,current/all_neg.clamp_min(1e-8),torch.full_like(current,float('inf'))).amin(1,keepdim=True)
    budget=torch.minimum(CAP*current.norm(dim=-1,keepdim=True),.95*safe)
    budget=torch.where(torch.stack(valid).all(0)&torch.isfinite(budget),budget,torch.zeros_like(budget))
    original=current
    y=original if mode=='stock' else original+budget*D[:,MODES.index(mode)-1]
    if (y<-1e-7).any():raise RuntimeError('negative conductance')
    return y,budget,(y-original).norm(dim=-1,keepdim=True)

@torch.no_grad()
def simulate(x,seed,tone,mode):
    n=len(x);X=torch.from_numpy(x.copy());assert torch.equal(X[0::2,:4],X[1::2,:4]);assert torch.allclose(X[0::2,4:].square().sum((1,2)),X[1::2,4:].square().sum((1,2)),rtol=1e-6)
    syn=GenesisSynapse(IN,HALF,USSynapseCfg(density=1.,sign='exc'),seed=seed+11);syn.learning_enabled=False
    tree=DendriticTree(HALF,IN,n_branch=7,seed=seed+17);tree.center_basal_drive=True
    pool=USNeuronPool(N,USNeuronCfg(sigma=0.,background_poisson_hz=0.,stochastic=False));pool.reset_state(n)
    mesh=CorticalSynapticMesh(1,N,seed=seed+23)
    p=torch.randperm(HALF,generator=torch.Generator().manual_seed(seed+333))
    z=torch.zeros(n,N);spikes=z;history=[];data={k:[] for k in ('branch','soma','margin','spike','mesh','plateau','raw','local','energy')};mass_error=[];norm_error=[];eligible=[]
    start=time.perf_counter_ns()
    for t in range(T):
        base=X[:,t];g=syn.drive(base).clamp_min(0)*4.
        local=tree.step(base,spikes[:,HALF:],apical_potential=pool.v_a[:,HALF:]);d=local
        if t>=4:
            d,budget,applied=redistribute(local,torch.stack(history,1),p,mode)
            mass_error.append((d.sum(-1)-local.sum(-1)).abs().max().item());norm_error.append((applied-(budget if mode!='stock' else 0)).abs().max().item());eligible.append(int((budget>1e-8).sum()))
        exc=torch.cat((g,d),dim=1);out=pool.step(exc,z,z,i_ext=torch.full_like(z,tone));spikes=out.s
        frame=mesh.integrate(spikes[None],torch.ones(1),None,t)
        history.append(local.clone())
        for k,v in dict(branch=tree.branch_v,soma=out.v_s_pre_reset,margin=out.v_s_pre_reset-out.theta_eff,spike=spikes,mesh=frame.activity,plateau=tree.plateau,raw=local,local=d,energy=pool.energy).items():data[k].append(v.clone())
    a={k:torch.stack(v,1) for k,v in data.items()};a['compact']=a['mesh'][:,-1]
    def contrast(v):
        q=(v[0::2]-v[1::2]);q=q[:,4:] if q.ndim>=3 else q;q=q.flatten(1).norm(dim=-1);return dict(distinct=int((q>1e-7).sum()),n=len(q),l2_mean=float(q.mean()),l2_max=float(q.max()))
    metric=dict(pairs=n//2,component_sample_ticks=n*T,wall_ms=(time.perf_counter_ns()-start)/1e6,spikes=int(torch.count_nonzero(a['spike'])),eventful=int((a['mesh'].flatten(1).norm(dim=-1)>0).sum()),spike_fraction=float((a['spike']!=0).float().mean()),post_margin_max=float(a['margin'][:,4:].max()),post_margin_min=float(a['margin'][:,4:].min()),local_mass_error=max(mass_error),local_dose_l2_error=max(norm_error),eligible_slots=sum(eligible),signed_conductance=bool((a['local']<0).any()),contrast={k:contrast(v) for k,v in a.items()})
    return metric,a

def panel(x,seed,tone):
    rs={m:simulate(x,seed,tone,m) for m in MODES};ref=rs['stock'][1]
    for m,(metrics,a) in rs.items():
        for k,v in a.items():
            if k!='compact' and not torch.equal(v[:,:4],ref[k][:,:4]):raise RuntimeError('prefix parity')
        metrics['vs_stock']={k:int(((v-ref[k])[:,4:] if v.ndim>=3 else v-ref[k]).flatten(1).norm(dim=1).gt(1e-7).sum()) for k,v in a.items()}
        if metrics['local_mass_error']>1e-5 or metrics['local_dose_l2_error']>1e-6 or metrics['signed_conductance']:raise RuntimeError('dose drift')
    return {m:r[0] for m,r in rs.items()}

def main(folder):
    groups=observed(folder);fit=np.concatenate([groups[k] for k in FIT]);cal=np.concatenate([groups[k] for k in CAL]);out=[]
    for seed in (15401,15403,15407,15409):
        # Shared tonic challenge only, never scaled afferents. FIT chooses the
        # lowest non-saturated eventful tone; native 1.5 separately recorded.
        tune=[dict(tone=t,receipt=simulate(fit,seed,t,'stock')[0]) for t in (1.5,2.,4.,8.,12.,16.,24.,32.)]
        ok=[r['tone'] for r in tune if .005<=r['receipt']['spike_fraction']<=.15 and r['receipt']['eventful']==len(fit)]
        selected=ok[0] if ok else None
        records={str(t):dict(cal=panel(cal,seed,t),held={str(k):panel(groups[k],seed,t) for k in HELD}) for t in sorted(set([1.5]+([selected] if selected is not None else [])))}
        out.append(dict(seed=seed,fit=tune,selected_tone=selected,records=records))
    return dict(scope='actual synapse/tree/pool/MESH component sample ticks; archived original amplitude; i_ext challenge not Flat physiology',tone_native_reference=1.5,cap=CAP,fit_sources=FIT,cal_sources=CAL,held_sources=HELD,records=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);a.output.write_text(json.dumps(main(a.folder),indent=2,allow_nan=False))
