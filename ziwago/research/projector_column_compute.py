"""Research-only detached dictionary projector products; all columns gathered."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from ziwago.organism.trainer_handoff import data_sha256
@dataclass(frozen=True)
class ColumnCompute:
    unique:torch.Tensor
    index:torch.Tensor
    weight_sha256:str
    def score(self,x):
        if x.shape[-1]!=self.unique.shape[0] or x.dtype!=self.unique.dtype or x.device!=self.unique.device or not torch.isfinite(x).all():raise ValueError("invalid observed feature")
        return (x@self.unique).index_select(-1,self.index)
    def report(self):
        return dict(width=self.unique.shape[0],columns=len(self.index),unique_columns=self.unique.shape[1],dense_products=self.unique.shape[0]*len(self.index),dictionary_products=self.unique.numel(),tensor_bytes=self.unique.numel()*self.unique.element_size()+self.index.numel()*self.index.element_size())
@torch.no_grad()
def compile_columns(w,*,expected_sha256):
    if w.ndim!=2 or not w.is_floating_point() or w.shape[1]<2 or not torch.isfinite(w).all() or data_sha256(w)!=expected_sha256:raise ValueError("unbound original readout")
    seen={};unique=[];ix=[]
    for i in range(w.shape[1]):
        col=w[:,i].detach().contiguous();raw=col.cpu().numpy().tobytes()
        if raw not in seen:seen[raw]=len(unique);unique.append(col.clone())
        ix.append(seen[raw])
    u=torch.stack(unique,dim=1);idx=torch.tensor(ix,dtype=torch.long,device=w.device)
    if data_sha256(u.index_select(1,idx))!=expected_sha256:raise RuntimeError("dictionary reconstruction mismatch")
    return ColumnCompute(u,idx,expected_sha256)
