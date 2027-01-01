"""Detached local alpha specialization with measured tonic null constraint.
No external targets; actual exposure-time component spike is local teacher.
Only bounded alpha changes on disposable component, no native Flat changes.
"""
from pathlib import Path
import argparse,json,torch,numpy as np
from component_apical import observed,FIT,CAL,HELD,T,IN,N
from ziwago.config import USNeuronCfg,USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.dendrite import DendriticTree
from ziwago.core.neuron import USNeuronPool
from ziwago.cortex.moe_cortex import CorticalSynapticMesh
CAP=.05;ETA=1.

def tonic_from_actual(tree,apical):
    th=torch.where(tree.bap_time[:,:,None]<tree.bac_window,torch.full_like(tree.branch_v,tree.theta_ca-tree.theta_drop),torch.full_like(tree.branch_v,tree.theta_ca));th-=((apical+70.)/30.).clamp(-1.,1.5)[:,:,None]*tree.w_apical_gate[None]*6.
    mg=1./(1.+(1./3.57)*torch.exp(-.062*tree.branch_v));return torch.sigmoid(-th/50.)*(1.+1.5*mg)

def project(v,n):
    return v-(v*n).sum(-1,keepdim=True)*n/n.square().sum(-1,keepdim=True).clamp_min(1e-12)

def fixed_norm(v,norm):
    return v*(norm/float(v.norm())) if float(v.norm())>1e-12 else torch.zeros_like(v)

@torch.no_grad()
def propose(a,alpha,seed):
    # Genuine local error, not supervised semantic target. FEP-style local
    # exposure derivative of the existing dendritic readout. 7D nullspace
    # per cell preserves the observed FIT mean tonic contribution to L.
    p=a['pred'];err=a['spike']-p;act=a['branch'];tonic=a['tonic'];L=(act*alpha[None,None]).sum(-1);tg=torch.tanh(.18*L+.025*L.square());chain=8.*(1.-tg.square())*(.18+.05*L)
    grad=(2.*err*.8*p*(1.-p)*chain)[:,:,:,None]
    plain=(grad*act).mean((0,1))*ETA;contrast=(grad*(act-tonic)).mean((0,1))*ETA;n=tonic.mean((0,1));local=project(contrast,n)
    perm=torch.randperm(alpha.shape[0],generator=torch.Generator().manual_seed(seed+333));sham=project(contrast[perm],n)
    # All proposed active directions use the same local-step displacement
    # norm, capped by common feasible bound and genuine gradient magnitude.
    norms=[float(q.norm()) for q in (plain,local,sham)];norm=min([CAP,*norms]);D=[fixed_norm(q,1.) for q in (plain,local,sham)];upper=2.5-alpha;lower=alpha-.1
    feasible=[]
    for q in D:
        v=torch.where(q>0,upper/q.clamp_min(1e-12),torch.where(q<0,lower/(-q).clamp_min(1e-12),torch.full_like(q,float('inf'))));feasible.append(float(v.min()))
    norm=min(norm,.95*min(feasible));norm=max(0.,norm)
    d={'stock':torch.zeros_like(alpha),'plain':D[0]*norm,'contrast_null':D[1]*norm,'permuted_null':D[2]*norm}
    values={k:alpha+v for k,v in d.items()};info={k:dict(norm=float(v.norm()),tonic_fit_projection_l2=float(((values[k]-alpha)*n).sum(-1).norm()),changed=int((values[k]!=alpha).sum())) for k,v in d.items()}
    return values,info

@torch.no_grad()
def sim(x,seed,tone,center,alpha=None):
 n=len(x);X=torch.from_numpy(x.copy());syn=GenesisSynapse(IN,N,USSynapseCfg(density=1.,sign='exc'),seed=seed+11);syn.learning_enabled=False;tree=DendriticTree(N,IN,n_branch=7,seed=seed+17);tree.center_basal_drive=center
 if alpha is not None:tree.alpha=alpha.clone()
 pool=USNeuronPool(N,USNeuronCfg(sigma=0.,background_poisson_hz=0.,stochastic=False));pool.reset_state(n);mesh=CorticalSynapticMesh(1,N,seed=seed+23);z=torch.zeros(n,N);spikes=z;rows={k:[] for k in ('raw','branch','tonic','pred','spike','mesh','margin')}
 for t in range(T):
  base=X[:,t];g=syn.drive(base).clamp_min(0)*4.;ap=pool.v_a.clone();raw=tree.step(base,spikes,apical_potential=ap);tonic=tonic_from_actual(tree,ap);p=tree.somatic_prediction().clone();out=pool.step(g+raw,z,z,i_ext=torch.full_like(z,tone));spikes=out.s;frame=mesh.integrate(spikes[None],torch.ones(1),None,t)
  for k,v in dict(raw=raw,branch=tree._last_branch_act,tonic=tonic,pred=p,spike=spikes,mesh=frame.activity,margin=out.v_s_pre_reset-out.theta_eff).items():rows[k].append(v.clone())
 return {k:torch.stack(v,1) for k,v in rows.items()},tree.alpha.clone(),n*T

def metric(a,ref,delta):
 def contrast(v):
  q=v[0::2]-v[1::2];q=q[:,4:] if q.ndim>=3 else q;q=q.flatten(1).norm(dim=1);return dict(pairs=len(q),distinct=int((q>1e-7).sum()),mean_l2=float(q.mean()))
 # Compare tonic drift on *held baseline* branch exposures, not re-read
 # altered physiology. Actual g_tree and spikes measured separately.
 drift=(ref['tonic']*delta[None,None]).sum(-1)
 return dict(brier_frozen=float((a['pred']-ref['spike']).square().mean()),brier_self=float((a['pred']-a['spike']).square().mean()),tonic_held_rms=float(drift.square().mean().sqrt()),raw_mean=float(a['raw'].mean()),actual_spike_changed=int((a['spike']!=ref['spike']).sum()),spikes=int(a['spike'].sum()),contrast={k:contrast(a[k]) for k in ('raw','margin','spike','mesh')})

def run(folder,seeds):
 g=observed(folder);fit=np.concatenate([g[k] for k in FIT]);cal=np.concatenate([g[k] for k in CAL]);out=[]
 for seed in seeds:
  # The tonic-null hypothesis is for the default uncentered tree, not the
  # already centered optional path. Same true reference and stress tones.
  for tone in (1.5,4.):
   a,alpha,n=sim(fit,seed,tone,False);values,info=propose(a,alpha,seed);rows={}
   for name,x in [('CAL',cal),*[(str(k),g[k]) for k in HELD]]:
    ref,_,t=sim(x,seed,tone,False);m={'stock':dict(component_sample_ticks=t,**metric(ref,ref,values['stock']-alpha))}
    for arm in ('plain','contrast_null','permuted_null'):
     v,_,t=sim(x,seed,tone,False,values[arm]);m[arm]=dict(component_sample_ticks=t,**metric(v,ref,values[arm]-alpha))
    rows[name]=m
   out.append(dict(seed=seed,tone=tone,fit_ticks=n,update=info,panels=rows))
 return dict(scope='component-only tonic-null local credit, fixed initial state, no Flat/target/decoder; local teacher actual observed component spikes',eta=ETA,cap=CAP,records=out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[15717,15719,15723,15729]);a=p.parse_args();torch.set_num_threads(1);a.output.write_text(json.dumps(run(a.folder,a.seeds),indent=2,allow_nan=False))
