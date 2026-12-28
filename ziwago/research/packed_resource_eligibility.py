"""Research-only exact packed local derivative with independent exception history."""
from __future__ import annotations
import math
import torch
from .resource_column_archive import digest

class PackedGainEligibility:
    def __init__(self,mask):
        if mask.ndim!=2 or mask.dtype!=torch.bool:raise ValueError("invalid native eligibility mask")
        self.shape=tuple(mask.shape);self.mask_sha=digest(mask);self.base=torch.zeros(mask.shape[1],dtype=torch.float64);self.indices=torch.empty(0,dtype=torch.int64);self.values=torch.empty(0,dtype=torch.float64)
    def validate(self,mask):
        if mask.shape!=self.shape or mask.dtype!=torch.bool or digest(mask)!=self.mask_sha:raise ValueError("stale eligibility topology")
    def materialize(self,mask):
        self.validate(mask);a=self.base[None,:]*mask;a.flatten()[self.indices]=self.values;return a
    def storage(self):return self.base.numel()*8+self.indices.numel()*8+self.values.numel()*8
    def step(self,state,pre,dpre,dt,gln,mask):
        self.validate(mask);state.validate(mask)
        if pre.shape!=self.base.shape or dpre.shape!=pre.shape or not torch.isfinite(pre).all() or not torch.isfinite(dpre).all() or not math.isfinite(dt) or dt<=0 or not math.isfinite(gln):raise ValueError("invalid packed derivative tick")
        rho=math.exp(-dt*max(0.,gln)/500.);c=self.shape[1]
        def update(u,e,x,dp):
            rec=u.double()*rho+(1-rho);r=rec.clamp(.05,1.)
            z=e*rho*((rec>.05)&(rec<1.));sp=x.clamp(0,1);der=dp*((x>0)&(x<1))
            return (z-.15*der)*(r-.15*sp>.05)
        # Union exceptions can be larger than resource exceptions: derivative
        # history is not identified by the current resource value alone.
        ix=torch.unique(torch.cat((state.indices,self.indices)),sorted=True)
        if len(ix):ix=ix[mask.flatten()[ix]]
        cols=ix%c;u=state.active[cols].clone();e=self.base[cols].clone()
        if len(state.indices):
            keep=mask.flatten()[state.indices];si=state.indices[keep];pos=torch.searchsorted(ix,si);u[pos]=state.values[keep]
        if len(self.indices):
            pos=torch.searchsorted(ix,self.indices);e[pos]=self.values
        vals=update(u,e,pre.double()[cols],dpre.double()[cols]);base=update(state.active,self.base,pre.double(),dpre.double())*mask.any(0)
        keep=vals.view(torch.int64)!=base[cols].view(torch.int64);self.base=base;self.indices=ix[keep];self.values=vals[keep]
        return len(base)+len(ix)
    def rebind(self,old,new,reset_indices):
        self.validate(old)
        if new.shape!=self.shape or new.dtype!=torch.bool or reset_indices.dtype!=torch.int64 or reset_indices.ndim!=1 or not len(reset_indices) or int(reset_indices.min())<0 or int(reset_indices.max())>=old.numel():raise ValueError("invalid derivative reset receipt")
        ix=torch.unique(reset_indices,sorted=True);diff=(old!=new).flatten().nonzero().flatten()
        if len(diff) and not torch.isin(diff,ix).all():raise ValueError("unreceipted derivative mutation")
        keep=~torch.isin(self.indices,ix);a=self.indices[keep];b=self.values[keep]
        affected=ix[new.flatten()[ix] & (self.base[ix%self.shape[1]].view(torch.int64)!=0)]
        a=torch.cat((a,affected));b=torch.cat((b,torch.zeros(len(affected),dtype=torch.float64)));order=a.argsort()
        self.indices=a[order];self.values=b[order];self.mask_sha=digest(new)
    def drive_jacobian(self,w,probe,mask,gain=1.):
        self.validate(mask)
        if w.shape!=self.shape or probe.shape!=self.base.shape or not torch.isfinite(w).all() or not torch.isfinite(probe).all():raise ValueError("invalid packed Jacobian")
        a=w.double()*mask*self.base[None,:]*probe.double()[None,:]*float(gain)
        if len(self.indices):
            ix=self.indices;cols=ix%self.shape[1];a.flatten()[ix]=w.double().flatten()[ix]*self.values*probe.double()[cols]*float(gain)
        return a
