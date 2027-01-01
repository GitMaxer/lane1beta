"""Conserved physical rotation with a third local rate-gradient constraint.
Mean, squared tree conductance, and first-order predicted population rate
remain fixed, with a matched-angle/source-independent tangent sham.
No external targets; actual native comparator remains authoritative.
"""
from __future__ import annotations
import math
from time import perf_counter_ns
import numpy as np
import torch
from blue_contact_native.upstream.native_adapter import BranchAdapter,array
from conserved_readout import redistribute
from physical_prediction import predict

def orth(x,*basis):
    z=np.asarray(x,float).copy();z-=z.mean()
    for b in basis:z-=b*(b@z)
    return z

def candidates(g,d,w,random,*,angle=.60):
    """Return common-admission candidate + sham. Preserve w·(g'−g)=0.
    If projection degenerates or either arm leaves [0,8], abstain both.
    """
    g,d,w,r=map(lambda x:np.asarray(x,float),(g,d,w,random));
    if g.ndim!=1 or not (g.shape==d.shape==w.shape==r.shape) or not np.isfinite(np.stack([g,d,w,r])).all() or np.any((g<0)|(g>8)) or not 0<=angle<=math.pi/4:raise ValueError('bad rotation input')
    old=g.astype(np.float32);mean=float(g.mean());x=g-mean;rho=np.linalg.norm(x);k=w-w.mean();kn=np.linalg.norm(k)
    if rho<1e-10 or kn<1e-12 or angle==0:return old,old.copy(),0.,'no_susceptible_rate_direction'
    u=x/rho;k/=kn;par=float(k@u);v=k-par*u;vn=np.linalg.norm(v)
    if vn<1e-9:return old,old.copy(),0.,'degenerate_rate_constraint'
    v/=vn;f=math.tan(angle/2.)*par/vn
    if abs(f)>=1-1e-8:return old,old.copy(),0.,'infeasible_angle'
    role=orth(d,u,v);rn=np.linalg.norm(role)
    if rn<1e-10:return old,old.copy(),0.,'no_role_tangent'
    role/=rn;sham=orth(r,u,v,role);sn=np.linalg.norm(sham)
    if sn<1e-10:return old,old.copy(),0.,'no_sham_tangent'
    sham/=sn;scale=math.sqrt(max(0.,1-f*f));c=math.cos(angle);s=math.sin(angle)
    a=mean+rho*(c*u+s*(f*v+scale*role));b=mean+rho*(c*u+s*(f*v+scale*sham))
    if np.any((a<0)|(a>8)|(b<0)|(b>8)):return old,old.copy(),0.,'range_bound'
    return a.astype(np.float32),b.astype(np.float32),float(angle),'admitted'

def rate_weight(pre,g,angle):
    m,j=predict(pre,g);rho=torch.linalg.vector_norm(g-g.mean());reach=(rho*math.sin(angle)*j.abs()).clamp(min=.025)
    # Smooth anticipated active cell count. Scale fixed by current actual
    # conductance radius and local transfer; no observed current-tick spike.
    scale=max(.025,float(reach.median()));z=torch.exp(-m.abs()/scale);w=(z/(1.+z)**2/scale)*j*pre.open_mask.float()
    return w.detach().cpu().numpy().reshape(-1),m.detach().cpu().numpy().reshape(-1),j.detach().cpu().numpy().reshape(-1)

def predict_count(pre,g):
    m,_=predict(pre,g);return int(((m>0)&pre.open_mask).sum())

class NeutralAdapter(BranchAdapter):
    def __init__(self,*args,seed,method='neutral',sham=False,angle=.60,**kwargs):
        super().__init__(*args,seed=seed,**kwargs);self.seed=seed;self.method=method;self.sham=bool(sham);self.angle=angle;self.prior=None;self.predictions={};self.direction_override=None;self.direction_receipts={}
        if method not in ('typed','fixed','neutral','fixed_count','neutral_count'):raise ValueError('unsupported neutral arm')
    def _invoke(self,cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs):
        g=super()._invoke(cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs);row=self.pending[cid][0];raw=array(g);key=(int(self.owner.chemistry.tick),cid)
        if self.prior is None or key not in self.prior:raise RuntimeError('missing antecedent state')
        pre=self.prior[key];d=array(tree.alpha).astype(float)@(np.asarray(row['presented_raw_projection'])-np.asarray(row['base_raw_projection']));self.direction_receipts[cid]=d.copy()
        if self.direction_override is not None:
            if cid not in self.direction_override:raise RuntimeError('missing diagnostic source direction')
            d=np.asarray(self.direction_override[cid],dtype=float)
        rnd=np.random.default_rng(self.seed+9000+cid).normal(size=len(d));t=perf_counter_ns()
        w,m,j=rate_weight(pre,g,self.angle)
        if self.method=='typed':a=b=raw[0].copy();theta=0.;why='typed'
        elif self.method.startswith('neutral'):a,b,theta,why=candidates(raw[0],d,w,rnd,angle=self.angle)
        else:
            a,theta=redistribute(raw[0],d,rnd,angle=self.angle);b,theta2=redistribute(raw[0],d,rnd,angle=self.angle,sham=True)
            if theta2!=theta:raise RuntimeError('fixed same-angle admission')
            why='admitted' if theta else 'fixed_abstain'
        oldcount=predict_count(pre,g)
        ap=torch.as_tensor(a.reshape(raw.shape).copy(),dtype=g.dtype,device=g.device);bp=torch.as_tensor(b.reshape(raw.shape).copy(),dtype=g.dtype,device=g.device)
        ac=predict_count(pre,ap);bc=predict_count(pre,bp)
        if self.method.endswith('_count') and (ac!=oldcount or bc!=oldcount):
            a=b=raw[0].copy();theta=0.;why='predicted_count_gate';ap=bp=g;ac=bc=oldcount
        y=b if self.sham else a;out=bp if self.sham else ap;pc=bc if self.sham else ac
        pred,_=predict(pre,out);self.predictions[key]=pred.detach().cpu().numpy().copy()
        normerr=abs(float(np.linalg.norm(y.astype(float))-np.linalg.norm(raw.astype(float))));sumerr=abs(float(y.astype(float).sum()-raw.astype(float).sum()));rateerr=abs(float(w.astype(float)@(y.astype(float)-raw[0].astype(float))))
        if normerr>2e-6 or sumerr>8e-6:raise RuntimeError('conservation violated')
        if self.method.startswith('neutral') and rateerr>2e-5*max(1.,np.linalg.norm(w.astype(float))):raise RuntimeError('rate gradient constraint violated')
        row.update(native_tree_before_redistribution=raw.tolist(),tree_conductance=y.reshape(raw.shape).tolist(),redistribution_angle=theta,redistribution_delta_norm=float(np.linalg.norm(y.astype(float)-raw[0].astype(float))),admission=why,rate_gradient_abs_error=rateerr,predicted_base_count=oldcount,predicted_delivered_count=pc,predict_compute_ns=perf_counter_ns()-t)
        return out
