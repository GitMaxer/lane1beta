"""Opt-in causal test of conserved redistribution of real dendritic output.
The ordinary tree runs once. Its zero-mean neuron contrast is rotated toward
local branch-delta direction, preserving total and squared conductance.
Not a production change; native output gate, thresholds, W, and clocks untouched.
"""
from __future__ import annotations
import numpy as np
import torch
from blue_contact_native.upstream.native_adapter import BranchAdapter,array

def redistribute(g,direction,random_direction,*,angle=.35,sham=False):
    g=np.asarray(g,dtype=np.float64);d=np.asarray(direction,dtype=np.float64);r=np.asarray(random_direction,dtype=np.float64)
    if g.ndim!=1 or g.shape!=d.shape or r.shape!=g.shape or not np.isfinite(np.stack([g,d,r])).all() or not (0<=angle<=np.pi/4) or np.any((g<0)|(g>8)):raise ValueError('finite native nonnegative conductance and bounded angle')
    mean=float(g.mean());x=g-mean;dn=d-d.mean();rr=r-r.mean();n=np.linalg.norm(x);k=np.linalg.norm(dn)
    if n<1e-10 or k<1e-10 or angle==0:return g.astype(np.float32),0.
    u=x/n;v=dn/k;dot=float(np.clip(u@v,-1.,1.));t=v-dot*u;tn=np.linalg.norm(t)
    if tn<1e-9:return g.astype(np.float32),0.
    t/=tn;rr-=u*(u@rr);rr-=t*(t@rr);rn=np.linalg.norm(rr)
    if rn<1e-9:return g.astype(np.float32),0.
    rr/=rn;theta=min(angle,float(np.arccos(dot)));c=np.cos(theta);s=np.sin(theta)
    a=mean+n*(c*u+s*t);b=mean+n*(c*u+s*rr)
    # Both arms share the same admission. Never clamp (clamping would alter dose).
    if np.any((a<0)|(a>8)|(b<0)|(b>8)):return g.astype(np.float32),0.
    return (b if sham else a).astype(np.float32),theta

class ConservedAdapter(BranchAdapter):
    def __init__(self,*args,seed,sham=False,angle=.35,**kwargs):
        super().__init__(*args,seed=seed,**kwargs);self.sham=bool(sham);self.angle=angle;self.seed=seed;self.direction_override=None;self.direction_receipts={}
    def _invoke(self,cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs):
        out=super()._invoke(cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs)
        row=self.pending[cid][0];g=array(out);delta=np.asarray(row['presented_raw_projection'])-np.asarray(row['base_raw_projection']);alpha=array(tree.alpha)
        if g.shape!=(1,alpha.shape[0]) or delta.shape!=(7,) or alpha.shape[1]!=7:raise RuntimeError('native readout ABI drift')
        direction=alpha.astype(float)@delta
        self.direction_receipts[cid]=direction.copy()
        if self.direction_override is not None:
            if cid not in self.direction_override:raise RuntimeError('missing diagnostic source direction')
            direction=np.asarray(self.direction_override[cid],dtype=float)
        rnd=np.random.default_rng(self.seed+9000+cid).normal(size=len(direction))
        y,theta=redistribute(g[0],direction,rnd,angle=self.angle,sham=self.sham)
        if not np.isclose(y.astype(float).sum(),g.astype(float).sum(),rtol=2e-7,atol=2e-6) or not np.isclose(np.sum(y.astype(float)**2),np.sum(g.astype(float)**2),rtol=2e-7,atol=2e-6):raise RuntimeError('conservation violated')
        row['native_tree_before_redistribution']=g.tolist();row['tree_conductance']=y.reshape(g.shape).tolist();row['redistribution_angle']=theta;row['redistribution_delta_norm']=float(np.linalg.norm(y.astype(float)-g[0].astype(float)))
        return torch.as_tensor(y.reshape(g.shape).copy(),dtype=out.dtype,device=out.device)
