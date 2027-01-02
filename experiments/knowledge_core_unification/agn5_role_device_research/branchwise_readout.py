"""Respect actual D1..D7 ownership while exploiting branch-null contact
contrast. Existing per-neuron FF affinity, actual dendritic alpha and optional
current native branch activity gate; no new HKB/decode or learned W.
"""
from __future__ import annotations
import numpy as np
import torch
from blue_contact_native.upstream.native_adapter import BranchAdapter,array,digest
from mesh_replay import MeshReceipt
from contact_readout import centered_unit,direction
from nullspace_readout import split
from physical_prediction import susceptibility
from adaptive_readout import mixed_direction
from conserved_readout import redistribute

def branchwise(alpha,ff,contacts,w,mask,activation=None):
 _,res=split(contacts,w,mask);a=np.asarray(alpha,float);f=np.asarray(ff,float)
 if a.ndim!=2 or a.shape[1]!=7 or f.shape!=(a.shape[0],64):raise ValueError('branch affinity ABI')
 v=f@res.T
 if activation is not None:
    gate=np.asarray(activation,float)
    if gate.shape==(1,a.shape[0],7):gate=gate[0]
    if gate.shape!=a.shape or not np.isfinite(gate).all():raise ValueError('actual native branch activity [N,7]')
    # Use a bounded relative gate. Retains quiet branch visibility, avoids
    # arbitrary amplification by treating activity as a continuous fraction.
    mag=abs(gate);g=.25+.75*mag/np.maximum(mag.max(axis=1,keepdims=True),1e-12);v*=g
 return centered_unit(np.sum(v*a,axis=1))

class BranchwiseAdapter(MeshReceipt,BranchAdapter):
 def __init__(self,*args,seed,method,sham=False,angle=.60,analytic=True,**kw):
    super().__init__(*args,seed=seed,**kw);self.seed=seed;self.method=method;self.sham=sham;self.angle=angle;self.analytic=analytic;self.prior=None
    if method not in ('branch','hybrid','branchwise','gated'):raise ValueError('method')
 def _invoke(self,cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs):
    out=super()._invoke(cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs);row=self.pending[cid][0];g=array(out);delta=np.asarray(row['presented_raw_projection'])-np.asarray(row['base_raw_projection']);alpha=array(tree.alpha).astype(float);ct=np.asarray(row['delivered'],float);ff=array(self.owner.moe_cortex.columns[cid].w_ff.w_slow).astype(float);w=array(tree.w_syn).astype(float);mask=self.masks[cid];base=centered_unit(alpha@delta)
    if self.method=='branch':d=base
    elif self.method=='hybrid':d=direction(alpha,delta,ff,ct,.5)
    else:
        h=branchwise(alpha,ff,ct,w,mask,np.asarray(row['branch_activity'],float) if self.method=='gated' else None);d=.5*(base+h)
    if self.analytic:
        pre=self.prior[(int(self.owner.chemistry.tick),cid)];ww,_,_=susceptibility(pre,out,angle=self.angle);d=mixed_direction(d,ww,1.)
    rnd=np.random.default_rng(self.seed+9000+cid).normal(size=len(d));y,t=redistribute(g[0],d,rnd,angle=self.angle,sham=self.sham);xx=g[0].astype(float);yy=y.astype(float)
    if not np.isclose(yy.sum(),xx.sum(),rtol=2e-7,atol=2e-6) or not np.isclose((yy**2).sum(),(xx**2).sum(),rtol=2e-7,atol=2e-6):raise RuntimeError('conservation')
    row.update(native_tree_before_redistribution=g.tolist(),tree_conductance=y.reshape(g.shape).tolist(),redistribution_angle=t,redistribution_delta_norm=float(np.linalg.norm(yy-xx)),branchwise_method=self.method,direction_sha=digest(d))
    return torch.as_tensor(y.reshape(g.shape).copy(),dtype=out.dtype,device=out.device)
