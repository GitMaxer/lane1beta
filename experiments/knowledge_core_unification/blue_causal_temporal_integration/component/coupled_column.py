"""Co-located global FF and branch drives, closer to Column.step addition.
Not a Flat run: actual component simulation, no recurrence between columns,
actual archived basal input, deterministic component RNG, fixed matrices.
All variants have identical 64 cells and same synapse/tree parameter shapes.
"""
from pathlib import Path
import argparse,json,time
import torch,numpy as np
from component_apical import observed,FIT,CAL,HELD,T,IN,N
from conserved_branch import redistribute
from conserved_delay import allocate
from ziwago.config import USNeuronCfg,USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.dendrite import DendriticTree
from ziwago.core.neuron import USNeuronPool
from ziwago.cortex.moe_cortex import CorticalSynapticMesh
MODES=('stock','static','temporal','permuted','fixed_delay','adaptive_delay','sham_delay')
TONES=(1.5,2.8,3.0,3.2,3.4,3.6,3.8,4.0,4.2,4.4)

@torch.no_grad()
def run(x,seed,tone,mode):
    n=len(x);X=torch.from_numpy(x.copy());syn=GenesisSynapse(IN,N,USSynapseCfg(density=1.,sign='exc'),seed=seed+11);syn.learning_enabled=False
    tree=DendriticTree(N,IN,n_branch=7,seed=seed+17);tree.center_basal_drive=True
    pool=USNeuronPool(N,USNeuronCfg(sigma=0.,background_poisson_hz=0.,stochastic=False));pool.reset_state(n);mesh=CorticalSynapticMesh(1,N,seed=seed+23)
    perm=torch.randperm(N,generator=torch.Generator().manual_seed(seed+333));z=torch.zeros(n,N);spikes=z;stash=z;prev=z;history=[]
    data={k:[] for k in ('branch','soma','margin','spike','mesh','raw','local','global','hold')};start=time.perf_counter_ns()
    for t in range(T):
        base=X[:,t];g=syn.drive(base).clamp_min(0)*4.;raw=tree.step(base,spikes,apical_potential=pool.v_a);hold=z;applied=raw
        if mode.endswith('_delay'):
            if 4<=t<T-1:hold=allocate(raw,prev,perm,mode.split('_')[0])
            applied=raw-hold+stash;stash=hold
        elif t>=4:applied,_,_=redistribute(raw,torch.stack(history,1),perm,mode)
        prev=raw;history.append(raw.clone());out=pool.step(g+applied,z,z,i_ext=torch.full_like(z,tone));spikes=out.s;frame=mesh.integrate(spikes[None],torch.ones(1),None,t)
        for k,v in dict(branch=tree.branch_v,soma=out.v_s_pre_reset,margin=out.v_s_pre_reset-out.theta_eff,spike=spikes,mesh=frame.activity,raw=raw,local=applied,hold=hold,**{"global":g}).items():data[k].append(v.clone())
    a={k:torch.stack(v,1) for k,v in data.items()};a['compact']=a['mesh'][:,-1];raw,local=a['raw'],a['local'];err=(raw.sum((1,2))-local.sum((1,2))).abs().max().item();assert err<2e-5 and (local>=0).all() and not stash.any()
    def contrast(v):
        q=v[0::2]-v[1::2];q=q[:,4:] if q.ndim>=3 else q;q=q.flatten(1).norm(dim=1);return dict(n=len(q),distinct=int((q>1e-7).sum()),mean_l2=float(q.mean()))
    m=dict(pairs=n//2,component_sample_ticks=n*T,wall_ms=(time.perf_counter_ns()-start)/1e6,spikes=int(torch.count_nonzero(a['spike'])),eventful=int((a['mesh'].flatten(1).norm(dim=-1)>0).sum()),mass_error=err,held_conductance=float(a['hold'].sum()),contrast={k:contrast(v) for k,v in a.items()})
    return m,a

def panel(x,seed,tone):
    rs={m:run(x,seed,tone,m) for m in MODES};base=rs['stock'][1]
    for m,(v,a) in rs.items():
        if any(not torch.equal(p[:,:4],base[k][:,:4]) for k,p in a.items() if k!='compact'):raise RuntimeError('prefix parity')
        v['raw_vs_stock_max']=float((a['raw'].sum((1,2))-base['raw'].sum((1,2))).abs().max());v['global_exact']=bool(torch.equal(a['global'],base['global']));v['vs_stock']={k:int(((p-base[k])[:,4:] if p.ndim>=3 else p-base[k]).flatten(1).norm(dim=1).gt(1e-7).sum()) for k,p in a.items()}
    return {m:r[0] for m,r in rs.items()}

def main(folder,seeds=(15401,15403,15407,15409)):
    groups=observed(folder);fit=np.concatenate([groups[k] for k in FIT]);cal=np.concatenate([groups[k] for k in CAL]);out=[]
    for seed in seeds:
        rows=[dict(tone=t,fit_stock=run(fit,seed,t,'stock')[0],cal_stock=run(cal,seed,t,'stock')[0],held={str(k):panel(groups[k],seed,t) for k in HELD}) for t in TONES];out.append(dict(seed=seed,records=rows))
    return dict(scope='actual co-located synapse/tree/pool/MESH, original dose, fixed tonic grid, no Flat, no trained receiver or token decoding',tones=TONES,records=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[15401,15403,15407,15409]);a=p.parse_args();torch.set_num_threads(1);a.output.write_text(json.dumps(main(a.folder,a.seeds),indent=2,allow_nan=False))
