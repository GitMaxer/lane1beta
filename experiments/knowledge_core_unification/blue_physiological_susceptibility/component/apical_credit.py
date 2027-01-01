"""Component-only branch operating point and exposure-bound credit audit.
Uses actual DendriticTree/USNeuronPool on previously observed basal waveforms.
No external label, decoder, native Flat, CA3, HKB, threshold/current changes.
Centering is a separate already-existing opt-in comparison, not equal dose.
"""
from pathlib import Path
import argparse,copy,json,time
import torch,numpy as np
from component_apical import observed,FIT,CAL,HELD,T,IN,N
from ziwago.config import USNeuronCfg,USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.dendrite import DendriticTree
from ziwago.core.neuron import USNeuronPool
from ziwago.cortex.moe_cortex import CorticalSynapticMesh
ETA=1.;CAP=.05;TONES=(1.5,4.)

@torch.no_grad()
def local_jacobian(tree,x,apical):
    """Fixed-plateau analytic local derivative dg_tree/d(w_apical_gate).
    Reuses actual post-step branch_v, bap_time, branch_on, branch_activity.
    Hard plateau transitions and zero-clamp boundaries are not differential
    events; return distance to branch threshold for audit.
    """
    mask=(torch.arange(tree.k,device=x.device)[:,None]==tree.mask[None,:]).to(x.dtype)
    u=x@(tree.w_syn*mask).T
    if tree.enable_deep_7level and tree.k>=5:u=torch.tanh(u)@tree.w_branch_cascade.T
    th=torch.where(tree.bap_time[:,:,None]<tree.bac_window,torch.full_like(tree.branch_v,tree.theta_ca-tree.theta_drop),torch.full_like(tree.branch_v,tree.theta_ca))
    ap=((apical+70.)/30.).clamp(-1.,1.5);th=th-ap[:,:,None]*tree.w_apical_gate[None]*6.
    mg=1./(1.+(1./3.57)*torch.exp(-.062*tree.branch_v));on=(tree.plateau>0).to(x.dtype)
    v=torch.sigmoid(u[:,None,:]-th/50.);f=1.+1.5*mg+2.*on
    derivative=v*(1.-v)*f*ap[:,:,None]*(6./50.)
    if getattr(tree,'center_basal_drive',False):
        q=torch.sigmoid(-th/50.);derivative=(derivative-q*(1.-q)*(1.+1.5*mg)*ap[:,:,None]*(6./50.))*(tree._last_branch_act>0)
    L=(tree.alpha[None]*tree._last_branch_act).sum(-1);t=torch.tanh(.18*L+.025*L.square())
    chain=8.*(1.-t.square())*(.18+.05*L) if tree.enable_deep_7level else ((L>0)&(L<8)).to(x.dtype)
    d=derivative*tree.alpha[None]*chain[:,:,None]
    return d,(tree.branch_v-th).abs(),L

@torch.no_grad()
def simulate(x,seed,tone,center,gate=None):
    n=len(x);X=torch.from_numpy(x.copy());syn=GenesisSynapse(IN,N,USSynapseCfg(density=1.,sign='exc'),seed=seed+11);syn.learning_enabled=False
    tree=DendriticTree(N,IN,n_branch=7,seed=seed+17);tree.center_basal_drive=center
    if gate is not None:tree.w_apical_gate=gate.clone()
    pool=USNeuronPool(N,USNeuronCfg(sigma=0.,background_poisson_hz=0.,stochastic=False));pool.reset_state(n);mesh=CorticalSynapticMesh(1,N,seed=seed+23)
    z=torch.zeros(n,N);spikes=z;rows={k:[] for k in ('raw','plateau','branch','apical','jac','distance','pred','spike','mesh','margin','basal_v')};start=time.perf_counter_ns()
    for t in range(T):
        base=X[:,t];g=syn.drive(base).clamp_min(0)*4.;apical=pool.v_a.clone();raw=tree.step(base,spikes,apical_potential=apical);jac,dist,_=local_jacobian(tree,base,apical);p=tree.somatic_prediction().clone()
        out=pool.step(g+raw,z,z,i_ext=torch.full_like(z,tone));spikes=out.s;frame=mesh.integrate(spikes[None],torch.ones(1),None,t)
        for k,v in dict(raw=raw,plateau=tree._last_on,branch=tree._last_branch_act,apical=apical,jac=jac,distance=dist,pred=p,spike=spikes,mesh=frame.activity,margin=out.v_s_pre_reset-out.theta_eff,basal_v=out.v_d).items():rows[k].append(v.clone())
    a={k:torch.stack(v,1) for k,v in rows.items()};return a,tree.w_apical_gate.clone(),dict(component_sample_ticks=n*T,wall_ms=(time.perf_counter_ns()-start)/1e6)

def summary(a,ref=None):
    p,s=a['pred'],a['spike'];jac=a['jac'];raw=a['raw'];r=ref['spike'] if ref is not None else s
    def contrast(v):
        d=(v[0::2]-v[1::2]);d=d[:,4:] if d.ndim>=3 else d;d=d.flatten(1).norm(dim=1);return dict(pairs=len(d),distinct=int((d>1e-7).sum()),mean_l2=float(d.mean()))
    return dict(raw_mean=float(raw.mean()),raw_gt75=int((raw>7.5).sum()),raw_exact8=int((raw==8.).sum()),raw_cells=raw.numel(),plateau_on=int(a['plateau'].sum()),plateau_cells=a['plateau'].numel(),branch_nonzero=int((a['branch']>0).sum()),apical_delta_abs_mean=float((a['apical']+70.).abs().mean()),jac_abs_mean=float(jac.abs().mean()),jac_abs_max=float(jac.abs().max()),branch_near_ignition=int((a['distance']<.1).sum()),spikes=int(s.sum()),spike_cells=s.numel(),brier_self=float((p-s).square().mean()),brier_frozen=float((p-r).square().mean()),changed_spike_cells_vs_reference=int((s!=r).sum()),mean_basal_voltage=float(a['basal_v'].mean()),contrast={k:contrast(a[k]) for k in ('raw','margin','spike','mesh')})

@torch.no_grad()
def propose(a,gate,seed):
    # local teacher is actual component spike after exposure, not a desired
    # token or externally chosen spike. No online updates during exposure.
    err=a['spike']-a['pred'];p=a['pred'];exposure=(a['distance']>.1).all(-1)
    # Negative derivative of Brier error, using actual branch sensitivity
    # and local endogenous output; ignore hard ignition-near exposures.
    slope=a['jac']*.8*(p*(1.-p))[:,:,:,None]
    d=(2.*err[:,:,:,None]*slope*exposure[:,:,:,None]).mean((0,1))*ETA
    d=d*min(1.,CAP/max(float(d.norm()),1e-12))
    # No amplifying a vanishing gradient. Equal norm sham just permutes
    # neuron assignments; no external source or global credit.
    perm=torch.randperm(gate.shape[0],generator=torch.Generator().manual_seed(seed+333));sham=d[perm]
    # Native plateau operator comparison, using the same endogenous local
    # error in place of actual apical teacher, not claiming native training.
    plateau=.0015*.5*(err[:,:,:,None]*a['plateau']).mean((0,1))
    return {k:(gate+u).clamp(-1.5,1.5) for k,u in dict(stock=torch.zeros_like(d),jacobian=d,sham=sham,plateau=plateau).items()},dict(delta_norm=float(d.norm()),sham_norm=float(sham.norm()),plateau_norm=float(plateau.norm()),nonzero_grad=int((d!=0).sum()),fit_exposure_count=int(exposure.sum()),all_exposures=exposure.numel())

def run(folder,seeds):
    groups=observed(folder);fit=np.concatenate([groups[k] for k in FIT]);cal=np.concatenate([groups[k] for k in CAL]);out=[]
    for seed in seeds:
        for center in (False,True):
            for tone in TONES:
                base,gate,fit_receipt=simulate(fit,seed,tone,center);gates,credit=propose(base,gate,seed);rows={}
                for name,x in [('CAL',cal),*[(str(k),groups[k]) for k in HELD]]:
                    b,_,bst=simulate(x,seed,tone,center);a={'stock':dict(**bst,**summary(b,b))}
                    for mode in ('jacobian','sham','plateau'):
                        v,_,st=simulate(x,seed,tone,center,gates[mode]);a[mode]=dict(**st,**summary(v,b),gate_changed=int((gates[mode]!=gate).sum()),gate_delta_l2=float((gates[mode]-gate).norm()))
                    rows[name]=a
                out.append(dict(seed=seed,centered=center,tone=tone,fit=dict(**fit_receipt,**summary(base)),credit=credit,panels=rows))
    return dict(scope='detached genuine component exposures; no new native Flat or semantic qualification; centered is different excitation operating point, not equal-dose intervention',fit_sources=FIT,cal_sources=CAL,held_sources=HELD,eta=ETA,cap=CAP,tone=TONES,records=out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[15701,15707,15711,15713]);a=p.parse_args();torch.set_num_threads(1);a.output.write_text(json.dumps(run(a.folder,a.seeds),indent=2,allow_nan=False))
