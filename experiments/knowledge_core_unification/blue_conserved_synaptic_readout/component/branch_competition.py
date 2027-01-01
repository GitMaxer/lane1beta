"""Conserved branch-specific competition with physiological admission.
Detached component-only; actual measured afferents, real core classes.
No external targets, no adjusted threshold, no extra branch conductance.
"""
from pathlib import Path
import argparse,json,time,torch,numpy as np
from component_apical import observed,FIT,CAL,HELD,T,IN,N
from ziwago.config import USNeuronCfg,USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.dendrite import DendriticTree
from ziwago.core.neuron import USNeuronPool
from ziwago.cortex.moe_cortex import CorticalSynapticMesh
MODES=('stock','static','slope','sensitivity','gated_slope','gated_sham','gated_static')
TONES=(1.5,2.8,3.0,3.2,3.4,3.6,3.8,4.0,4.2,4.4)
CAP=.15; TAU=1.; FLOOR=.6

def centered_unit(x,mask):
    n=mask.sum(-1,keepdim=True);y=(x-(x*mask).sum(-1,keepdim=True)/n.clamp_min(1))*mask
    d=y.norm(dim=-1,keepdim=True);return torch.where(d>1e-8,y/d.clamp_min(1e-8),torch.zeros_like(y)),d

@torch.no_grad()
def compete(raw,history,alpha,margin,energy,refr,perm,mode):
    if mode not in MODES or raw.ndim!=2 or history.ndim!=4 or history.shape[0]!=len(raw) or history.shape[2:]!=(raw.shape[1],7) or history.shape[1]<2 or alpha.shape!=(raw.shape[1],7) or any(t.shape!=raw.shape for t in (margin,energy,refr)):raise ValueError('shape')
    if not all(torch.isfinite(t).all() for t in (raw,history,alpha,margin,energy,refr)) or (raw<0).any() or (energy<0).any() or (energy>1).any():raise ValueError('finite nonnegative drive and physical energy')
    if not torch.equal(perm.sort().values,torch.arange(raw.shape[1],device=raw.device)):raise ValueError('permutation')
    # Observed previous local dendritic branches, exact native alpha. The
    # first wave and prior physical ticks only; never current/future spikes.
    branch=history*alpha[None,None,:,:]
    mean=branch.mean(1).sum(-1);w=torch.linspace(-1,1,history.shape[1],device=raw.device,dtype=raw.dtype);slope=(branch*w[None,:,None,None]).mean(1).sum(-1)
    active=(energy>=FLOOR)&(refr<=0)
    sens=(1.+margin.abs()/TAU).reciprocal()
    directions=[];valid=[]
    for signal in (mean,slope,sens,slope*sens,slope[:,perm]*sens,mean*sens):
        u,d=centered_unit(signal,active);directions.append(u);valid.append(d>1e-8)
    D=torch.stack(directions,1);worst=(-D).clamp_min(0).amax(1)
    safe=torch.where(worst>1e-8,raw/worst.clamp_min(1e-8),torch.full_like(raw,float('inf'))).amin(1,keepdim=True)
    # Identical local support and norm budget for every non-stock direction
    # on the same state; no extra excitatory conductance and no energy gain.
    energy_budget=(energy*active).sum(-1,keepdim=True)/active.sum(-1,keepdim=True).clamp_min(1)
    b=torch.minimum(CAP*energy_budget*raw.norm(dim=-1,keepdim=True),.95*safe)
    admit=torch.stack(valid).all(0)&(active.sum(-1,keepdim=True)>=2)&torch.isfinite(b)&(b>1e-8)
    b=torch.where(admit,b,torch.zeros_like(b))
    y=raw if mode=='stock' else raw+b*D[:,MODES.index(mode)-1]
    if (y<-1e-7).any():raise RuntimeError('negative excitation')
    delta=y-raw
    eps=(delta.sum(-1).abs()).max().item();norm=(delta.norm(dim=-1,keepdim=True)-(b if mode!='stock' else 0)).abs().max().item()
    if eps>1e-5 or norm>1e-6 or (delta[~active]!=0).any():raise RuntimeError('dose/support drift')
    return y,b,dict(dose_error=eps,norm_error=norm,eligible=int(admit.sum()),active=int(active.sum()),capacity=float(b.sum()))

@torch.no_grad()
def simulate(x,seed,tone,mode):
    n=len(x);X=torch.from_numpy(x.copy());syn=GenesisSynapse(IN,N,USSynapseCfg(density=1.,sign='exc'),seed=seed+11);syn.learning_enabled=False
    tree=DendriticTree(N,IN,n_branch=7,seed=seed+17);tree.center_basal_drive=True
    pool=USNeuronPool(N,USNeuronCfg(sigma=0.,background_poisson_hz=0.,stochastic=False));pool.reset_state(n);mesh=CorticalSynapticMesh(1,N,seed=seed+23)
    perm=torch.randperm(N,generator=torch.Generator().manual_seed(seed+333));z=torch.zeros(n,N);spikes=z;history=[];prev_margin=z;rows=[]
    tape={k:[] for k in ('raw','applied','global','branch','margin','spike','mesh','energy','refr')};start=time.perf_counter_ns()
    for t in range(T):
        base=X[:,t];g=syn.drive(base).clamp_min(0)*4.;raw=tree.step(base,spikes,apical_potential=pool.v_a);y=raw
        if t>=4:y,_,r=compete(raw,torch.stack(history,1),tree.alpha,prev_margin,pool.energy,pool.refr,perm,mode);rows.append(r)
        history.append(tree._last_branch_act.clone());out=pool.step(g+y,z,z,i_ext=torch.full_like(z,tone));spikes=out.s;prev_margin=out.v_s_pre_reset-out.theta_eff;frame=mesh.integrate(spikes[None],torch.ones(1),None,t)
        for k,v in dict(raw=raw,applied=y,branch=tree.branch_v,margin=prev_margin,spike=spikes,mesh=frame.activity,energy=pool.energy,refr=pool.refr,**{'global':g}).items():tape[k].append(v.clone())
    a={k:torch.stack(v,1) for k,v in tape.items()};a['compact']=a['mesh'][:,-1]
    def contrast(v):
        q=v[0::2]-v[1::2];q=q[:,4:] if q.ndim>=3 else q;q=q.flatten(1).norm(dim=1);return dict(n=len(q),distinct=int((q>1e-7).sum()),mean_l2=float(q.mean()))
    m=dict(pairs=n//2,component_sample_ticks=n*T,wall_ms=(time.perf_counter_ns()-start)/1e6,spikes=int(torch.count_nonzero(a['spike'])),eventful=int((a['mesh'].flatten(1).norm(dim=-1)>0).sum()),max_dose_error=max(r['dose_error'] for r in rows),max_norm_error=max(r['norm_error'] for r in rows),eligible_slots=sum(r['eligible'] for r in rows),active_cells=sum(r['active'] for r in rows),capacity=sum(r['capacity'] for r in rows),contrast={k:contrast(v) for k,v in a.items()})
    return m,a

def first_event(a,b,j):
    ids=(a['spike'][j]!=b['spike'][j]).any(-1).nonzero().flatten()
    if len(ids)==0:return None
    t=int(ids[0]);assert t>=4
    delta={k:float((a[k][j,:t+1].sum(-1)-b[k][j,:t+1].sum(-1)).abs().max()) for k in ('raw','applied','global')}
    cell=(a['spike'][j,t]!=b['spike'][j,t]).nonzero().flatten()
    return dict(first=t,cells=len(cell),per_tick_mass_matched=max(delta.values())<=1e-5,max_dose_error=delta,base_margin_min=float(b['margin'][j,t,cell].min()),base_margin_max=float(b['margin'][j,t,cell].max()))

def panel(x,seed,tone):
    runs={m:simulate(x,seed,tone,m) for m in MODES};b=runs['stock'][1]
    for mode,(m,a) in runs.items():
        if any(not torch.equal(p[:,:4],b[k][:,:4]) for k,p in a.items() if k!='compact'):raise RuntimeError('initial prefix parity')
        if not torch.equal(a['global'],b['global']):raise RuntimeError('global drive changed')
        m['first_events']=[first_event(a,b,j) for j in range(len(x))];m['first_changed']=sum(e is not None for e in m['first_events']);m['first_matched']=sum(e is not None and e['per_tick_mass_matched'] for e in m['first_events'])
        m['raw_window_mass_vs_stock_max']=float((a['raw'].sum((1,2))-b['raw'].sum((1,2))).abs().max())
    return {m:r[0] for m,r in runs.items()}

def main(folder,seeds):
    groups=observed(folder);fit=np.concatenate([groups[k] for k in FIT]);cal=np.concatenate([groups[k] for k in CAL]);out=[]
    for seed in seeds:
        rows=[dict(tone=t,fit_stock=simulate(fit,seed,t,'stock')[0],cal_stock=simulate(cal,seed,t,'stock')[0],held={str(k):panel(groups[k],seed,t) for k in HELD}) for t in TONES];out.append(dict(seed=seed,records=rows))
    return dict(scope='actual component sample ticks; full co-located drives, elapsed physical margin/energy gate, no Flat, no trained receiver or semantic test',tones=TONES,cap=CAP,tau=TAU,floor=FLOOR,records=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[15601,15607,15611,15613]);args=p.parse_args();torch.set_num_threads(1);args.output.write_text(json.dumps(main(args.folder,args.seeds),indent=2,allow_nan=False))
