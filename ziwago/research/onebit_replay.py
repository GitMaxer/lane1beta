"""Research-only lossy packed one-bit groupwise two-level latent replay."""
from __future__ import annotations
from hashlib import sha256
import numpy as np
import torch

class OneBitReplay:
    def __init__(self,x,group=32):
        if not isinstance(x,torch.Tensor) or x.ndim!=2 or len(x)==0 or x.dtype!=torch.float32 or not torch.isfinite(x).all() or group not in (8,16,32,64) or x.shape[1]%group:
            raise ValueError("invalid latent replay source")
        self.shape=tuple(x.shape);self.group=group
        a=x.detach().cpu().double().reshape(len(x),-1,group);lo=a.amin(-1);hi=a.amax(-1)
        for _ in range(8):
            b=a>(lo[...,None]+hi[...,None])*.5
            l=(~b).sum(-1);h=b.sum(-1)
            lo=torch.where(l>0,(a*(~b)).sum(-1)/l.clamp_min(1),lo)
            hi=torch.where(h>0,(a*b).sum(-1)/h.clamp_min(1),hi)
        self.lo=lo.float();self.hi=hi.float();b=a>(self.lo.double()[...,None]+self.hi.double()[...,None])*.5
        self.bits=np.packbits(b.numpy(),axis=-1,bitorder="little")
        self.source_sha256=sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        self.archive_sha256=self._digest()
    def _digest(self):
        return sha256(str((self.shape,self.group,self.source_sha256)).encode()+self.lo.numpy().tobytes()+self.hi.numpy().tobytes()+self.bits.tobytes()).hexdigest()
    def restore(self,source_sha256,archive_sha256):
        if source_sha256!=self.source_sha256 or archive_sha256!=self._digest():raise ValueError("latent archive binding mismatch")
        b=torch.from_numpy(np.unpackbits(self.bits,axis=-1,count=self.group,bitorder="little").astype(bool))
        return torch.where(b,self.hi[...,None],self.lo[...,None]).reshape(self.shape)
    def report(self):
        return dict(original_bytes=self.shape[0]*self.shape[1]*4,packed_payload_bytes=self.bits.nbytes+self.lo.numel()*4+self.hi.numel()*4,source_digest_bytes=32,archive_digest_bytes=32)
