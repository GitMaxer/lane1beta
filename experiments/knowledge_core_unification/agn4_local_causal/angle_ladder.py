"""Conserved source-conditioned readout with causal antecedent count gate.
The fixed geometric proposals are evaluated in one factorized math batch.
Select largest count-preserving angle; no actual extra steps, no target label.
Joint mode is experimental matched-sham admission; own mode is deployable
without querying a sham at inference, evaluated separately.
"""
from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter_ns
import numpy as np
import torch
from blue_contact_native.upstream.native_adapter import BranchAdapter,array
from conserved_readout import redistribute
from factorized_prediction import Kernel

ANGLES=(.60,.45,.35,.20,.10)
@dataclass(frozen=True)
class Choice:
    index:int
    angle:float
    predicted_count:int
    base_count:int
    candidate:np.ndarray
    admitted_angles:tuple

def select(props,counts,angles,method,sham=False):
    """Pure selection from fixed proposals. Baseline index zero, pair order.
    Count only, independent of spike identities/content. Diagnostics never use
    real future emitted events to choose. Exact matched sham for joint mode.
    """
    if method not in ('typed','fixed','fixed_joint','ladder_joint','ladder_own'):raise ValueError('bad selection method')
    if len(props)!=1+2*len(angles) or len(counts)!=len(props):raise ValueError('bad proposal grid')
    base=int(counts[0]);eligible=[]
    for i,angle in enumerate(angles):
        a,b=1+2*i,2+2*i
        if angle<=0:continue
        legal=(counts[a]==base and counts[b]==base) if method in ('fixed_joint','ladder_joint') else counts[b if sham else a]==base
        if legal:eligible.append(i)
    if method=='typed':chosen=None
    elif method=='fixed':chosen=0 if angles[0]>0 else None
    elif method=='fixed_joint':chosen=0 if 0 in eligible else None
    else:chosen=eligible[0] if eligible else None
    ix=0 if chosen is None else 1+2*chosen+int(sham)
    return Choice(ix,0. if chosen is None else float(angles[chosen]),int(counts[ix]),base,np.asarray(props[ix],dtype=np.float32),tuple(float(angles[i]) for i in eligible))

class LadderAdapter(BranchAdapter):
    def __init__(self,*args,seed,method='ladder_joint',sham=False,**kwargs):
        super().__init__(*args,seed=seed,**kwargs);self.seed=seed;self.method=method;self.sham=bool(sham);self.prior=None;self.predictions={}
    def _invoke(self,cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs):
        g=super()._invoke(cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs);row=self.pending[cid][0];raw=array(g);key=(int(self.owner.chemistry.tick),cid)
        if self.prior is None or key not in self.prior:raise RuntimeError('missing antecedent state')
        pre=self.prior[key];d=array(tree.alpha).astype(float)@(np.asarray(row['presented_raw_projection'])-np.asarray(row['base_raw_projection']));rnd=np.random.default_rng(self.seed+9000+cid).normal(size=len(d));t=perf_counter_ns()
        props=[raw[0].copy()];angles=[]
        for angle in ANGLES:
            a,x=redistribute(raw[0],d,rnd,angle=angle);b,y=redistribute(raw[0],d,rnd,angle=angle,sham=True)
            if x!=y:raise RuntimeError('angle mismatch')
            props.extend([a,b]);angles.append(x)
        proposal_ns=perf_counter_ns()-t;t=perf_counter_ns();kernel=Kernel(pre);model_ns=perf_counter_ns()-t;t=perf_counter_ns();batched=torch.as_tensor(np.stack(props),dtype=g.dtype,device=g.device)
        counts,margin=kernel.counts(batched);predict_ns=perf_counter_ns()-t;ch=select(props,counts.cpu().numpy(),angles,self.method,self.sham)
        out=batched[ch.index:ch.index+1].clone();self.predictions[key]=margin[ch.index:ch.index+1].detach().cpu().numpy().copy()
        yy=ch.candidate.astype(float);xx=raw[0].astype(float)
        if abs(yy.sum()-xx.sum())>8e-6 or abs(np.linalg.norm(yy)-np.linalg.norm(xx))>2e-6:raise RuntimeError('conservation violated')
        row.update(native_tree_before_redistribution=raw.tolist(),tree_conductance=out.detach().cpu().numpy().tolist(),redistribution_angle=ch.angle,redistribution_delta_norm=float(np.linalg.norm(yy-xx)),chosen_index=ch.index,base_count=ch.base_count,predicted_count=ch.predicted_count,admitted_angles=ch.admitted_angles,proposal_ns=proposal_ns,kernel_ns=model_ns,predict_ns=predict_ns)
        return out
