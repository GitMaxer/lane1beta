"""AGN-4 bounded local susceptibility readout, no future state at inference.
A per-zone mixture of current source contrast and predicted physiological
susceptibility is fit on observed physical effect, not answer labels. All
rotations retain AGN-3 conservation/admission. Sham uses exact same direction
basis/angle and separate tangent. No persistent native parameters changed.
"""
from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter_ns
import numpy as np
import torch
from blue_contact_native.upstream.native_adapter import BranchAdapter,array
from conserved_readout import redistribute
from physical_prediction import susceptibility,predict

ANGLE=.35
LAM=(0.,.5,1.)

def mixed_direction(d,w,lam):
    d=np.asarray(d,float);w=np.asarray(w,float)
    if d.shape!=w.shape or d.ndim!=1 or not np.isfinite(d).all() or not np.isfinite(w).all() or np.any((w<0)|(w>1)) or not 0<=lam<=1:raise ValueError('bad physical direction')
    x=d-d.mean();n=np.linalg.norm(x)
    if n<1e-12 or lam==0:return d.copy()
    y=x*w;y-=y.mean();yn=np.linalg.norm(y)
    if yn<1e-12:return d.copy()
    return (1-lam)*x+lam*y*(n/yn)

class AdaptiveAdapter(BranchAdapter):
    def __init__(self,*args,seed,policy=(0.,0.),variant='direct',angle=ANGLE,**kwargs):
        super().__init__(*args,seed=seed,**kwargs);self.seed=seed;self.policy=tuple(float(x) for x in policy);self.variant=variant;self.angle=float(angle);self.prior=None;self.predictions={}
        if len(self.policy)!=len(self.trees) or any(x not in LAM for x in self.policy):raise ValueError('bounded per-zone policy')
        if self.variant not in ('typed','direct','sham','shuffled','heuristic'):raise ValueError('unknown readout mode')
    def _invoke(self,cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs):
        g=super()._invoke(cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs);row=self.pending[cid][0];raw=array(g)
        key=(int(self.owner.chemistry.tick),cid)
        if self.prior is None or key not in self.prior:raise RuntimeError('missing same-tick antecedent state')
        pre=self.prior[key];delta=np.asarray(row['presented_raw_projection'])-np.asarray(row['base_raw_projection']);alpha=array(tree.alpha)
        if raw.shape!=(1,alpha.shape[0]) or delta.shape!=(7,) or alpha.shape[1]!=7:raise RuntimeError('physical shape drift')
        t=perf_counter_ns();w,m,j=susceptibility(pre,g,angle=self.angle);predict_ns=perf_counter_ns()-t
        if self.variant=='shuffled':w=w[np.random.default_rng(self.seed+10001+cid).permutation(len(w))]
        if self.variant=='heuristic':
            v=array(pre.state['v_s']-pre.state['theta']).reshape(-1);reach=.25
            w=.1+.9*np.exp(-.5*(abs(v)/reach)**2)*array(pre.open_mask).reshape(-1)
        direction=mixed_direction(alpha.astype(float)@delta,w,self.policy[cid]);rnd=np.random.default_rng(self.seed+9000+cid).normal(size=len(direction));t=perf_counter_ns()
        if self.variant=='typed':y=raw[0].copy();theta=0.
        else:y,theta=redistribute(raw[0],direction,rnd,angle=self.angle,sham=self.variant=='sham')
        rotate_ns=perf_counter_ns()-t
        if not np.isclose(y.astype(float).sum(),raw.astype(float).sum(),rtol=2e-7,atol=2e-6) or not np.isclose(np.sum(y.astype(float)**2),np.sum(raw.astype(float)**2),rtol=2e-7,atol=2e-6):raise RuntimeError('conservation violation')
        out=torch.as_tensor(y.reshape(raw.shape).copy(),dtype=g.dtype,device=g.device)
        predicted,_=predict(pre,out);self.predictions[key]=predicted.detach().cpu().numpy().copy()
        row.update(native_tree_before_redistribution=raw.tolist(),tree_conductance=y.reshape(raw.shape).tolist(),redistribution_angle=theta,redistribution_delta_norm=float(np.linalg.norm(y.astype(float)-raw[0].astype(float))),policy_lambda=self.policy[cid],readout_variant=self.variant,predict_ns=predict_ns,rotation_ns=rotate_ns,near_count=int(np.sum((w>.5) & array(pre.open_mask).reshape(-1))))
        return out

def evidence_pair(a,b,base_a,base_b,sham_a,sham_b):
    """Observed same-state paired event reward; no target or label score.
    Count-neutral Hamming removes pure firing-rate effects. Reward penalizes
    shifts from the existing typed response and sham specificity.
    """
    vals=[np.asarray(z,dtype=bool).reshape(-1) for z in (a,b,base_a,base_b,sham_a,sham_b)];a,b,ba,bb,sa,sb=vals
    if not all(z.shape==a.shape for z in vals):raise ValueError('event shape')
    h=int(np.count_nonzero(a!=b));rd=abs(int(a.sum())-int(b.sum()));neutral=h-rd
    drift=abs(int(a.sum())-int(ba.sum()))+abs(int(b.sum())-int(bb.sum()));sh=int(np.count_nonzero(sa!=sb))
    return dict(bits=h,neutral=neutral,count_delta=rd,drift=drift,sham_bits=sh,reward=neutral+.25*h-.25*drift-.25*sh)

def choose(evidence,*,previous=0.):
    """Conservative per-zone fit from finite actual FIT receipts.
    Must beat fixed and its own matched sham, without worsening neutral events.
    Deterministic tie -> lowest parameter. No HELD inputs.
    """
    if set(evidence)!=set(LAM) or any(not v for v in evidence.values()):raise ValueError('missing FIT arms')
    report={k:{n:sum(r[n] for r in v) for n in ('bits','neutral','drift','sham_bits','reward')} for k,v in evidence.items()}
    base=report[0.];valid=[k for k in LAM[1:] if report[k]['reward']>base['reward'] and report[k]['neutral']>=base['neutral'] and report[k]['bits']>report[k]['sham_bits'] and report[k]['bits']>0]
    use=max(valid,key=lambda k:(report[k]['reward'],-k)) if valid else 0.
    return use,report
