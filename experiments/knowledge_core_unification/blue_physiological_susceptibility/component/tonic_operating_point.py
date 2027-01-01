"""Detached operating-point challenge using actual tree branch state.
Partial subtraction of observed tonic term is experimental, not a native
configuration change. Each non-stock control retains the conditional total
of the partial arm on its own actual state. Same input and shared clock.
"""
from pathlib import Path
import argparse,json,time,torch,numpy as np
from component_apical import observed,FIT,CAL,HELD,T,IN,N
from ziwago.config import USNeuronCfg,USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.dendrite import DendriticTree
from ziwago.core.neuron import USNeuronPool
from ziwago.cortex.moe_cortex import CorticalSynapticMesh
LAMBDAS=(0.,.5,.75,.875,.9375,.96875,.984375,1.)
MODES=('stock','partial','proportional','permuted')

@torch.no_grad()
def partial_drive(tree,apical,fraction):
    if getattr(tree,'center_basal_drive',False):raise ValueError('expects the actual uncentered branch receipt')
    if not 0<=fraction<=1:raise ValueError('bounded subtraction')
    th=torch.where(tree.bap_time[:,:,None]<tree.bac_window,torch.full_like(tree.branch_v,tree.theta_ca-tree.theta_drop),torch.full_like(tree.branch_v,tree.theta_ca))
    ap=((apical+70.)/30.).clamp(-1.,1.5);th=th-ap[:,:,None]*tree.w_apical_gate[None]*6.
    mg=1./(1.+(1./3.57)*torch.exp(-.062*tree.branch_v));tonic=torch.sigmoid(-th/50.)*(1.+1.5*mg)
    branch=(tree._last_branch_act-fraction*tonic).clamp_min(0.);L=(tree.alpha[None]*branch).sum(-1)
    return (8.*torch.tanh(.18*L+.025*L.square()) if tree.enable_deep_7level else L.clamp(0,8)).clamp(0,8)

def apply(raw,partial,perm,mode):
    if not torch.isfinite(raw).all() or not torch.isfinite(partial).all() or (raw<0).any() or (partial<0).any() or (partial>raw+1e-6).any():raise ValueError('nonnegative lower-activation envelope')
    if mode=='stock':return raw
    if mode=='partial':return partial
    if mode=='proportional':return (raw.double()*(partial.double().sum(-1,keepdim=True)/raw.double().sum(-1,keepdim=True).clamp_min(1e-12))).to(raw.dtype)
    if mode=='permuted':return partial[:,perm]
    raise ValueError('mode')

@torch.no_grad()
def sim(x,seed,tone,fraction,mode,start=4):
    n=len(x);X=torch.from_numpy(x.copy());syn=GenesisSynapse(IN,N,USSynapseCfg(density=1.,sign='exc'),seed=seed+11);syn.learning_enabled=False
    tree=DendriticTree(N,IN,n_branch=7,seed=seed+17);pool=USNeuronPool(N,USNeuronCfg(sigma=0.,background_poisson_hz=0.,stochastic=False));pool.reset_state(n);mesh=CorticalSynapticMesh(1,N,seed=seed+23)
    perm=torch.randperm(N,generator=torch.Generator().manual_seed(seed+333));z=torch.zeros(n,N);spikes=z;rows={k:[] for k in ('raw','target','applied','global','margin','spike','mesh','basal_v')};wall_start=time.perf_counter_ns()
    for t in range(T):
        base=X[:,t];g=syn.drive(base).clamp_min(0)*4.;ap=pool.v_a.clone();raw=tree.step(base,spikes,apical_potential=ap);target=partial_drive(tree,ap,fraction) if t>=start else raw
        if fraction==0 and not torch.equal(target,raw):raise RuntimeError('zero subtraction not exact')
        y=apply(raw,target,perm,mode) if t>=start and fraction>0 else raw
        out=pool.step(g+y,z,z,i_ext=torch.full_like(z,tone));spikes=out.s;frame=mesh.integrate(spikes[None],torch.ones(1),None,t)
        for k,v in dict(raw=raw,target=target,applied=y,margin=out.v_s_pre_reset-out.theta_eff,spike=spikes,mesh=frame.activity,basal_v=out.v_d,**{'global':g}).items():rows[k].append(v.clone())
    a={k:torch.stack(v,1) for k,v in rows.items()};a['compact']=a['mesh'][:,-1];m=dict(component_sample_ticks=n*T,wall_ms=(time.perf_counter_ns()-wall_start)/1e6,post_raw_mean=float(a['raw'][:,4:].mean()),post_applied_mean=float(a['applied'][:,4:].mean()),post_basal_v_mean=float(a['basal_v'][:,4:].mean()),post_spikes=int(a['spike'][:,4:].sum()),post_sparsity=float((a['spike'][:,4:]!=0).float().mean()),target_mass_maxerror=float((a['target'].double().sum(-1)-a['applied'].double().sum(-1)).abs().max()))
    def contrast(v):
        q=v[0::2]-v[1::2];q=q[:,4:] if q.ndim>=3 else q;q=q.flatten(1).norm(dim=1);return dict(pairs=len(q),distinct=int((q>1e-7).sum()),mean_l2=float(q.mean()))
    m['contrast']={k:contrast(a[k]) for k in ('applied','margin','spike','mesh','compact')};return m,a

def first(a,b,j,start=4):
    q=(a['spike'][j]!=b['spike'][j]).any(-1).nonzero().flatten()
    if not len(q):return None
    t=int(q[0]);assert t>=start
    err=float((a['applied'][j,:t+1].double().sum(-1)-b['applied'][j,:t+1].double().sum(-1)).abs().max());return dict(tick=t,per_tick_equal_mass=err<=1e-5,max_error=err)

def panel(x,seed,tone,f,start=4):
    arms={m:sim(x,seed,tone,f,m,start) for m in MODES};b=arms['stock'][1]
    for m,(metric,a) in arms.items():
        if any(not torch.equal(p[:,:start],b[k][:,:start]) for k,p in a.items() if k!='compact'):raise RuntimeError('prefix parity')
        if not torch.equal(a['global'],b['global']):raise RuntimeError('global drive changed')
        if m!='stock' and metric['target_mass_maxerror']>1e-5:raise RuntimeError('conditional target mass mismatch')
        if m in ('proportional','permuted'):
            u=arms['partial'][1];events=[first(u,a,i,start) for i in range(len(x))];metric['partial_vs_control_first_changed']=sum(e is not None for e in events);metric['partial_vs_control_first_matched']=sum(e is not None and e['per_tick_equal_mass'] for e in events);metric['first_events']=events
    return {m:r[0] for m,r in arms.items()}

def run(folder,seeds,start=4,fractions=LAMBDAS,source_set=HELD):
    g=observed(folder);fit=np.concatenate([g[k] for k in FIT]);cal=np.concatenate([g[k] for k in CAL]);out=[]
    for seed in seeds:
        for tone in (1.5,4.):
            for f in fractions:
                rows={str(k):panel(g[k],seed,tone,f,start) for k in source_set};out.append(dict(seed=seed,tone=tone,fraction=f,fit_stock=sim(fit,seed,tone,f,'stock',start)[0],cal_stock=sim(cal,seed,tone,f,'stock',start)[0],held=rows))
    return dict(scope='component-only tonic operating point; stock vs lower excitation not dose matched; three lower-tonic arms conditionally mass matched; no native default change or semantic test',lambdas=fractions,source_set=source_set,intervention_start=start,records=out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[15701,15707,15711,15713]);p.add_argument('--start',type=int,choices=[0,4],default=4);p.add_argument('--fractions',type=float,nargs='+',default=list(LAMBDAS));p.add_argument('--sources',type=int,nargs='+',default=list(HELD));a=p.parse_args();torch.set_num_threads(1);a.output.write_text(json.dumps(run(a.folder,a.seeds,a.start,a.fractions,a.sources),indent=2,allow_nan=False))
