"""Bounded causal per-zone tangent operator, actual component challenge.

Global synapse always sees the unchanged current afferent. Only the local
seven-branch input receives a same-norm orientation change after a prefix.
No source/GOA/HKB mutation, decoder, teacher, or Flat execution.
"""
import argparse,json,math,time
from pathlib import Path
import numpy as np
import torch
from component_apical import observed,FIT,CAL,HELD,IN,N,HALF,T
from ziwago.config import USNeuronCfg,USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.dendrite import DendriticTree
from ziwago.core.neuron import USNeuronPool
from ziwago.cortex.moe_cortex import CorticalSynapticMesh

MODES=('identity','relative','static','permuted')
ANGLE_CAP=.15

@torch.no_grad()
def tangent(x,previous,anchor,mode):
    if mode not in MODES or x.shape!=previous.shape or x.shape!=anchor.shape or x.shape[-1]!=64:
        raise ValueError('expect same 64D local zone tensor')
    # One shared observed angle, independent of which compatible direction is
    # tested. No future, target, external geometry, or cross-zone mixing.
    norm=x.norm(dim=-1,keepdim=True);pn=previous.norm(dim=-1,keepdim=True)
    u=x/norm.clamp_min(1e-12)
    dot=(previous*u).sum(-1,keepdim=True)
    orth0=previous-u*dot
    theta=(2*torch.atan2(orth0.norm(dim=-1,keepdim=True),dot)).clamp(0,ANGLE_CAP)
    source=anchor if mode=='static' else previous.roll(17,-1) if mode=='permuted' else previous
    orth=source-u*(source*u).sum(-1,keepdim=True)
    on=orth.norm(dim=-1,keepdim=True)
    admit=(norm>1e-8)&(pn>1e-8)&(on>1e-8)&(theta>1e-8)
    rot=u*theta.cos()-orth/on.clamp_min(1e-12)*theta.sin()
    y=torch.where(admit,norm*rot,x)
    if mode=='identity':y=x
    # Same compute path in all arms, including the identity return.
    return y,admit,theta

@torch.no_grad()
def simulate(x,seed,gain,mode):
    if mode not in MODES or len(x)%2 or x.shape[1:]!=(T,IN):raise ValueError('panel')
    n=len(x);X=torch.from_numpy(x.copy()).reshape(n,T,2,64)
    syn=GenesisSynapse(IN,HALF,USSynapseCfg(density=1.0,sign='exc'),seed=seed+11);syn.learning_enabled=False
    tree=DendriticTree(HALF,IN,n_branch=7,seed=seed+17);tree.center_basal_drive=True
    pool=USNeuronPool(N,USNeuronCfg(sigma=0.,background_poisson_hz=0.,stochastic=False));pool.reset_state(n)
    mesh=CorticalSynapticMesh(1,N,seed=seed+23)
    z=torch.zeros(n,N);spikes=z;neutral=torch.full((n,HALF),-70.)
    branch=[];soma=[];raster=[];frames=[];angles=[];norm_errors=[];admitted=[]
    prefix=X[:,:4].mean(1);start=time.perf_counter_ns()
    for t in range(T):
        base=X[:,t]
        if t>=4:
            local,admit,theta=tangent(base,X[:,t-1],prefix,mode)
            angles.append(theta);admitted.append(admit)
            norm_errors.append((local.norm(dim=-1)-base.norm(dim=-1)).abs())
        else: local=base
        g=syn.drive(base.reshape(n,IN)*gain);g=(g-g.mean(1,keepdim=True)).clamp_min(0)
        d=tree.step(local.reshape(n,IN)*gain,spikes[:,HALF:],apical_potential=neutral)
        spikes=pool.step(torch.cat([g,d],dim=1)*1.6,z,z).s
        out=mesh.integrate(spikes[None],torch.ones(1),None,t)
        branch.append(tree.branch_v.clone());soma.append(pool.v_s.clone());raster.append(spikes.clone());frames.append(out.activity.clone())
    a={k:torch.stack(v,1) for k,v in dict(branch=branch,soma=soma,spikes=raster,mesh=frames).items()}
    a['compact']=a['mesh'][:,4:].mean(1)
    def contrast(v):
        d=(v[0::2]-v[1::2]);d=d[:,4:] if v.ndim>=3 else d
        q=d.flatten(1).norm(dim=1);return dict(distinct=int((q>1e-7).sum()),n=len(q),l2_mean=float(q.mean()),l2_max=float(q.max()))
    return dict(n_sequences=n,n_pairs=n//2,component_sample_ticks=n*T,
                neural_cells=N,global_calls=T,dendrite_calls=T,mesh_calls=T,
                nominal_global_macs=n*T*IN*HALF,nominal_dendrite_projection_macs=n*T*IN*7,
                compact_width=a['compact'].shape[-1],nonzero_spikes=int(torch.count_nonzero(a['spikes'])),
                eligible_local_slots=int(torch.stack(admitted).sum()),total_local_slots=len(admitted)*n*2,
                max_angle=float(torch.stack(angles).max()),max_local_norm_error=float(torch.stack(norm_errors).max()),
                contrast={k:contrast(v) for k,v in a.items()},wall_ms=(time.perf_counter_ns()-start)/1e6),a

def panel(x,seed,gain):
    runs={m:simulate(x,seed,gain,m) for m in MODES};ref=runs['identity'][1]
    result={}
    for m,(metrics,state) in runs.items():
        errors={}
        for k,v in state.items():
            if k!='compact' and not torch.equal(v[:,:4],ref[k][:,:4]):raise RuntimeError('pre-action component prefix differs')
            d=(v-ref[k]);d=d[:,4:] if v.ndim>=3 else d;q=d.flatten(1).norm(dim=1)
            errors[k]=dict(distinct=int((q>1e-7).sum()),n=len(q),mean_l2=float(q.mean()))
        metrics['vs_identity']=errors
        if metrics['max_local_norm_error']>1e-6:raise RuntimeError('norm budget drift')
        result[m]=metrics
    return result

def main(folder):
    groups=observed(folder)
    cal=np.concatenate([groups[k] for k in CAL])
    out=[]
    # stress gain was selected on previous FIT-only spike calibration; no
    # choice based on the held results of this new operator.
    for seed in (14301,14303,14307,14309):
        out.append(dict(seed=seed,groups={str(g):{'cal':panel(cal,seed,g),
            'held':{str(k):panel(groups[k],seed,g) for k in HELD}} for g in (1.,64.)}))
    return dict(scope='actual component sample ticks; conditional per-zone rotation; no Flat or semantic qualification',
                angle_cap=ANGLE_CAP,held_sources=HELD,cal_sources=CAL,records=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);a.output.write_text(json.dumps(main(a.folder),indent=2,allow_nan=False))
