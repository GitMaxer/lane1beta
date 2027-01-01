"""Differentiable local contrast plasticity on actual antecedent physiology.
Only an external N×7 shadow affinity residual is trained. Native W, thresholds,
source, contact dose, tree state and clocks remain immutable. Objective uses
model-predicted physical event contrast and count preservation, not target
answers; actual native held qualification separate.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import torch
from blue_contact_native.upstream.native_adapter import BranchAdapter,array,digest
from conserved_readout import redistribute
from physical_prediction import predict,PreTree
ANGLE=.60
TEMP=.12

@dataclass
class Record:
    pre:PreTree
    tree:torch.Tensor
    source_delta:torch.Tensor
    alpha:torch.Tensor
    random:torch.Tensor
    base_prob:torch.Tensor
    actual_spikes:np.ndarray

def torch_rot(g,d,r,angle=ANGLE):
    g=g.reshape(-1).double();d=d.reshape(-1).double();r=r.reshape(-1).double();mean=g.mean();x=g-mean;dn=d-d.mean();rr=r-r.mean();n=torch.linalg.vector_norm(x);k=torch.linalg.vector_norm(dn)
    if n.detach().item()<1e-10 or k.detach().item()<1e-10:return g.float().unsqueeze(0)
    u=x/n;v=dn/k;dot=torch.clamp(u@v,-1+1e-12,1-1e-12);t=v-dot*u;tn=torch.linalg.vector_norm(t)
    if tn.detach().item()<1e-9:return g.float().unsqueeze(0)
    t=t/tn;rr=rr-u*(u@rr);rr=rr-t*(t@rr);rn=torch.linalg.vector_norm(rr)
    if rn.detach().item()<1e-9:return g.float().unsqueeze(0)
    rr=rr/rn;theta=torch.minimum(torch.tensor(angle,dtype=torch.float64),torch.acos(dot));c=torch.cos(theta);s=torch.sin(theta)
    a=mean+n*(c*u+s*t);b=mean+n*(c*u+s*rr)
    if bool(((a<0)|(a>8)|(b<0)|(b>8)).any().detach()):return g.float().unsqueeze(0)
    return a.float().unsqueeze(0)

def softprob(rec,residual):
    d=(rec.alpha.double()+residual.double())@rec.source_delta.double();g=torch_rot(rec.tree,d,rec.random)
    m,_=predict(rec.pre,g)
    return (torch.sigmoid(m/TEMP)*rec.pre.open_mask.float()).reshape(-1)

def objective(pairs,residual,protected=(),penalty=.75):
    vals=[]
    for a,b in pairs:
        pa,pb=softprob(a,residual),softprob(b,residual);v=pa-pb
        # A pure one-cell rate difference yields approximately zero contrast
        # after subtracting the squared population count difference; opposing
        # changes survive. Small role-contrast reward prevents degenerate zero.
        neutral=(v*v).sum()-(v.sum())**2
        activity=(pa.sum()-a.base_prob.sum())**2+(pb.sum()-b.base_prob.sum())**2
        vals.append(neutral+.1*(v*v).sum()-.5*activity)
    if not vals:return residual.sum()*0.
    score=torch.stack(vals).mean()
    if protected:
        loss=torch.stack([((softprob(r,residual)-p)**2).sum() for r,p in protected]).mean();score=score-penalty*loss
    return score

def train(pairs,alpha,initial,*,steps=20,protected=(),penalty=.75):
    alpha=torch.as_tensor(alpha,dtype=torch.float64);delta=torch.as_tensor(initial,dtype=torch.float64).clone();center=alpha-alpha.mean(dim=0,keepdim=True);scale=float(torch.linalg.vector_norm(center));cap=.25*scale;step=.035*scale;history=[]
    if cap<1e-12 or not pairs:return delta,dict(updates=0,history=[],cap=cap,final_norm=float(torch.linalg.vector_norm(delta)),path_norm=0.)
    for i in range(steps):
        x=delta.detach().requires_grad_(True);loss=objective(pairs,x,protected,penalty);grad=torch.autograd.grad(loss,x)[0];grad=grad-grad.mean(dim=0,keepdim=True);gn=float(torch.linalg.vector_norm(grad));before=delta.clone()
        if math.isfinite(gn) and gn>1e-8:
            y=delta+step*grad.detach()/gn;y=y-y.mean(dim=0,keepdim=True);yn=float(torch.linalg.vector_norm(y));delta=y*(min(1.,cap/max(yn,1e-30)))
        else:delta=delta.clone()
        dn=float(torch.linalg.vector_norm(delta-before));history.append(dict(step=i,score=float(loss.detach()),gradient_norm=gn,realized_update=dn,delta_norm=float(torch.linalg.vector_norm(delta))))
    with torch.no_grad():final=float(objective(pairs,delta,protected,penalty))
    return delta,dict(updates=sum(x['realized_update']>0 for x in history),history=history,cap=cap,final_norm=float(torch.linalg.vector_norm(delta)),path_norm=sum(x['realized_update'] for x in history),final_score=final)

def permuted(delta,seed):
    r=np.random.default_rng(seed);i=r.permutation(delta.shape[0]);j=r.permutation(delta.shape[1]);return delta[i][:,j].clone()

class MapAdapter(BranchAdapter):
    def __init__(self,*args,seed,residuals,sham=False,angle=ANGLE,**kwargs):
        super().__init__(*args,seed=seed,**kwargs);self.seed=seed;self.residuals=tuple(np.asarray(v,dtype=float).copy() for v in residuals);self.sham=bool(sham);self.angle=angle
        if len(self.residuals)!=len(self.trees):raise ValueError('map ownership')
    def _invoke(self,cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs):
        g=super()._invoke(cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs);row=self.pending[cid][0];raw=array(g);alpha=array(tree.alpha).astype(float);delta=np.asarray(row['presented_raw_projection'])-np.asarray(row['base_raw_projection']);res=self.residuals[cid]
        if res.shape!=alpha.shape or not np.isfinite(res).all() or np.linalg.norm(res)> .25*np.linalg.norm(alpha-alpha.mean(0))+1e-7:raise ValueError('local shadow residual outside trust radius')
        direction=(alpha+res)@delta;rnd=np.random.default_rng(self.seed+9000+cid).normal(size=len(direction));y,t=redistribute(raw[0],direction,rnd,angle=self.angle,sham=self.sham)
        yy=y.astype(float);xx=raw[0].astype(float)
        if abs(yy.sum()-xx.sum())>8e-6 or abs(np.linalg.norm(yy)-np.linalg.norm(xx))>2e-6:raise RuntimeError('local map conservation')
        row.update(native_tree_before_redistribution=raw.tolist(),tree_conductance=y.reshape(raw.shape).tolist(),redistribution_angle=t,redistribution_delta_norm=float(np.linalg.norm(yy-xx)),shadow_digest=digest(res),shadow_norm=float(np.linalg.norm(res)))
        return torch.as_tensor(y.reshape(raw.shape).copy(),dtype=g.dtype,device=g.device)
