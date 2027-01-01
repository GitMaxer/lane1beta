"""Decompose actual typed delivered contact signal into native weighted
branch-visible and branch-null subspaces. No stimulus change; only the
conserved downstream readout direction changes. No second decoder/memory.
"""
from __future__ import annotations
import numpy as np
import torch
from blue_contact_native.upstream.native_adapter import BranchAdapter,array,digest
from conserved_readout import redistribute
from physical_prediction import susceptibility
from adaptive_readout import mixed_direction
from mesh_replay import MeshReceipt
from contact_readout import centered_unit

def split(contacts,w,mask):
 c=np.asarray(contacts,float);w=np.asarray(w,float);m=np.asarray(mask,bool)
 if c.shape!=w.shape or c.shape!=m.shape or c.shape!=(7,64) or np.any(c[~m]!=0) or not np.isfinite(c).all() or not np.isfinite(w).all():raise ValueError('actual native contact ABI')
 # Restrict to actual delivered support; no virtual widening of 32 contacts.
 support=m&(c!=0);u=w*support;dot=(c*u).sum(1);ss=(u*u).sum(1)
 p=u*np.divide(dot,ss,out=np.zeros_like(dot),where=ss>1e-30)[:,None];r=c-p
 if np.max(abs((r*u).sum(1)))>1e-9 or not np.allclose((p*p).sum()+(r*r).sum(),(c*c).sum(),rtol=1e-10,atol=1e-12):raise RuntimeError('orthogonal split')
 return p,r

class NullReadout(MeshReceipt,BranchAdapter):
 def __init__(self,*args,seed,component,sham=False,angle=.60,analytic=True,**kw):
    super().__init__(*args,seed=seed,**kw);self.seed=seed;self.component=component;self.sham=bool(sham);self.angle=angle;self.analytic=analytic;self.prior=None
    if component not in ('branch','parallel','null','full'):raise ValueError('component')
 def _invoke(self,cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs):
    out=super()._invoke(cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs);row=self.pending[cid][0];g=array(out);delta=np.asarray(row['presented_raw_projection'])-np.asarray(row['base_raw_projection']);alpha=array(tree.alpha).astype(float);contacts=np.asarray(row['delivered'],float);w=array(tree.w_syn).astype(float);mask=self.masks[cid];ff=array(self.owner.moe_cortex.columns[cid].w_ff.w_slow).astype(float)
    p,r=split(contacts,w,mask);u={'parallel':p,'null':r,'full':contacts}
    d=centered_unit(alpha@delta) if self.component=='branch' else centered_unit(ff@u[self.component].sum(0))
    if self.analytic:
      if self.prior is None:raise RuntimeError('missing current causal pre-state')
      pre=self.prior[(int(self.owner.chemistry.tick),cid)];ww,_,_=susceptibility(pre,out,angle=self.angle);d=mixed_direction(d,ww,1.)
    rnd=np.random.default_rng(self.seed+9000+cid).normal(size=len(d));y,t=redistribute(g[0],d,rnd,angle=self.angle,sham=self.sham);xx=g[0].astype(float);yy=y.astype(float)
    if not np.isclose(yy.sum(),xx.sum(),rtol=2e-7,atol=2e-6) or not np.isclose((yy**2).sum(),(xx**2).sum(),rtol=2e-7,atol=2e-6):raise RuntimeError('conservation')
    row.update(native_tree_before_redistribution=g.tolist(),tree_conductance=y.reshape(g.shape).tolist(),redistribution_angle=t,redistribution_delta_norm=float(np.linalg.norm(yy-xx)),component=self.component,null_energy=float((r*r).sum()),parallel_energy=float((p*p).sum()),native_dot_residual=float(abs((r*w*mask).sum(1)).max()),component_dir_digest=digest(d))
    return torch.as_tensor(y.reshape(g.shape).copy(),dtype=out.dtype,device=out.device)
