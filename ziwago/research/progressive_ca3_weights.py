"""Research-only 4+2 packed progressive native matrix and certified row radii."""
from __future__ import annotations
import torch
from .progressive_certified_keys import ProgressiveCertifiedKeys

class ProgressiveWeight:
    def __init__(self,w,group=32):
        if w.ndim!=2 or w.shape[0]!=w.shape[1] or w.dtype!=torch.float32 or not torch.isfinite(w).all() or w.diag().count_nonzero() or w.abs().max()>1:raise ValueError("invalid native matrix")
        self.width=w.shape[1];self.index=ProgressiveCertifiedKeys(w,group)
        # Row L2 upper bound from packed group residual bounds, plus FP32
        # materialization slack. Explicitly audit original training weight.
        self.radius=self.index.radius.double().norm(dim=1)+2e-6
        if bool(((w.double()-self.unpack().double()).norm(dim=1)>self.radius).any()):raise RuntimeError("native residual bound exceeded")
    def unpack(self):
        z=self.index;packed=torch.stack((z.codes&15,z.codes>>4),dim=-1).flatten(1).to(torch.int8)-8
        a=packed.reshape(len(packed),-1,z.group).double()*z.scale.double()[...,None]
        r=torch.stack(tuple((z.res_codes>>s)&3 for s in (0,2,4,6)),dim=-1).flatten(1).to(torch.int8)-1
        a+=r.reshape_as(a).double()*z.res_scale.double()[...,None]
        return a.reshape(len(a),self.width).float()
    def bytes(self):return self.index.report()["resident_tensor_bytes"]
