"""M87 independent native dendritic microfields over disjoint rich axes.
Each neuronal group consumes the unchanged 64D prefix and its actual
subset of rich M through native DendriticTree synapses; no Mesh readout.
Total rich coordinate count and K*D extra weight slots match shared tree.
Prefix weights copied per group in this diagnostic (not a storage claim).
"""
from copy import deepcopy
import numpy as np
import torch
from ziwago.core.dendrite import DendriticTree
from .local_dendritic_intervention import pin
class GroupedDendrites:
    def __init__(self,source,groups,*,preserve_state=False):
        if type(source)is not DendriticTree or source.d<=64 or source.n%groups or (source.d-64)%groups or groups<1:raise ValueError('equal nonempty physical groups')
        self.n=source.n;self.d=source.d;self.k=source.k;self.groups=[];self.shards=[];self.slices=[];self.match_energy=False
        nw=(source.d-64)//groups;nn=source.n//groups
        for g in range(groups):
            idx=torch.arange(64+g*nw,64+(g+1)*nw);ns=slice(g*nn,(g+1)*nn);d=deepcopy(source)
            d.n=nn;d.d=64+nw;d.mask=torch.cat((source.mask[:64],source.mask[idx]));d.w_syn=torch.cat((source.w_syn[:,:64],source.w_syn[:,idx]),dim=1);d.alpha=source.alpha[ns].clone();d.w_apical_gate=source.w_apical_gate[ns].clone();d._branch_mask_cache=None;d._branch_mask_key=None
            if preserve_state:
                for k in ('branch_v','plateau','bap_time','bursts','_last_branch_act','_last_on','_last_somatic_pred','_last_somatic_target'):
                    v=getattr(source,k);setattr(d,k,None if v is None else v[:,ns].clone())
                d._ca_fraction_last=(d.plateau>0).float().mean()
            else:d.reset_state(1)
            assert torch.equal(d.w_syn[:,:64],source.w_syn[:,:64]);self.groups.append(d);self.shards.append(idx);self.slices.append(ns)
        self._sync() if preserve_state else self.reset_state(1)
    def split(self,x):
        rich=[x[...,idx.to(x.device)] if d.d>64 else x[...,64:64] for idx,d in zip(self.shards,self.groups)]
        if self.match_energy:
            if any(d.d==64 for d in self.groups):raise ValueError('do not redistribute omitted group energy')
            old=(x[...,64:]**2).sum(-1,keepdim=True);new=sum((v*v).sum(-1,keepdim=True) for v in rich)
            gain=torch.sqrt(old/new.clamp_min(1e-20));gain=torch.where(new>1e-20,gain,torch.zeros_like(gain))
            rich=[v*gain for v in rich]
        return [torch.cat((x[...,:64],v),dim=-1) for v in rich]
    def reset_state(self,batch,device=None,dtype=torch.float32):
        for d in self.groups:d.reset_state(batch,device=device,dtype=dtype)
        self._sync()
    def _sync(self):
        for k in ('branch_v','plateau','bap_time','bursts','_last_branch_act','_last_on','_last_somatic_pred'):
            setattr(self,k,torch.cat([getattr(d,k) for d in self.groups],dim=1))
        self._last_somatic_target=None if any(d._last_somatic_target is None for d in self.groups) else torch.cat([d._last_somatic_target for d in self.groups],dim=1)
        self._ca_fraction_last=(self.plateau>0).float().mean()
    @torch.no_grad()
    def step(self,x,s,apical_potential=None,dt=1.,*,plateau_receipt=None):
        return self.step_split(self.split(x),s,apical_potential,dt=dt,plateau_receipt=plateau_receipt)
    @torch.no_grad()
    def step_split(self,inputs,s,apical_potential=None,dt=1.,*,plateau_receipt=None):
        if len(inputs)!=len(self.groups) or any(x.shape[-1]!=d.d for x,d in zip(inputs,self.groups)):raise ValueError("one correctly sized input per group")
        out=[];receipt=[]
        for d,xi,ns in zip(self.groups,inputs,self.slices):
            ap=None if apical_potential is None else apical_potential[...,ns];r=[] if plateau_receipt is not None else None
            out.append(d.step(xi,s[...,ns],ap,dt=dt,plateau_receipt=r))
            if r is not None:receipt.extend(r)
        self._sync()
        if plateau_receipt is not None:plateau_receipt.append(torch.cat(receipt,dim=1))
        return torch.cat(out,dim=-1)
    def theta(self):
        return tuple(pin(getattr(d,k)) for d in self.groups for k in ('mask','w_syn','alpha','w_branch_cascade','w_apical_gate'))
    def syn_slots(self):return sum(d.w_syn[:,64:].numel() for d in self.groups)
