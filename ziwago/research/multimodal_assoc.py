"""Research-only actual key/value memory proposals, no native vote authority."""
from __future__ import annotations
import math
import torch
def unit(x):
    v=x.detach().float().reshape(-1)
    if not torch.isfinite(v).all() or not v.norm():raise ValueError("invalid observed key component")
    return torch.nn.functional.normalize(v,dim=0)
def key(binary,ec,dg,ca3,context,mode):
    if mode=="binary":return unit(binary)
    if mode=="continuous":return unit(ca3)
    if mode!="multimodal":raise ValueError("invalid key mode")
    # Equal contribution from each informative native modality.
    return torch.cat(tuple(unit(x) for x in (ec,dg,ca3,context)))/2
class AssociativeBank:
    def __init__(self,x,y,ridge=.1):
        if x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or not len(x) or not torch.isfinite(x).all() or not torch.isfinite(y).all() or not 0<ridge or not math.isfinite(ridge):raise ValueError("invalid actual association rows")
        self.x=x.detach().clone();self.y=y.detach().clone();a=x.double();b=y.double();self.w=(a.T@torch.linalg.solve(a@a.T+ridge*torch.eye(len(x),dtype=torch.float64),b)).float()
    def predict(self,q,method):
        if q.shape!=(self.x.shape[1],) or not torch.isfinite(q).all():raise ValueError("invalid actual query")
        s=self.x@q;v,ix=torch.sort(s,descending=True,stable=True);i=int(ix[0]);margin=float(v[0]-v[1]) if len(v)>1 else float(v[0])
        if method=="nearest":p=self.y[i]
        elif method=="ridge":p=q@self.w
        elif method=="soft20":p=torch.softmax(20*s,0)@self.y
        else:raise ValueError("invalid association proposal")
        return dict(pred=p>0,identity=i,similarity=float(v[0]),margin=margin,accepted=bool(float(v[0])>=.9 and margin>=.1))
    def report(self):
        return dict(records=len(self.x),key_width=self.x.shape[1],value_width=self.y.shape[1],key_value_bytes=(self.x.numel()+self.y.numel())*4,ridge_weight_bytes=self.w.numel()*4)
