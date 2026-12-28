"""Research-only packed spike-support Dice and bounded residual fusion."""
from __future__ import annotations
import numpy as np
import torch
from .centered_certified_index import CenteredCertifiedIndex

_POP = np.array([int(i).bit_count() for i in range(256)],dtype=np.uint8)

class PackedSpikeSet:
    def __init__(self, x):
        if x.ndim != 2 or x.dtype != torch.bool or len(x) < 2 or x.shape[1] == 0:
            raise ValueError("invalid binary spikes")
        self.width=x.shape[1]
        self.bits=np.packbits(x.cpu().numpy(),axis=1,bitorder="little")
        self.count=_POP[self.bits].sum(1,dtype=np.int64)
    def score(self,q):
        if q.shape!=(self.width,) or q.dtype!=torch.bool:raise ValueError("invalid spike query")
        b=np.packbits(q.cpu().numpy(),bitorder="little")
        den=self.count+_POP[b].sum(dtype=np.int64)
        hit=_POP[self.bits & b].sum(1,dtype=np.int64)
        # Empty/empty is no spike evidence, not perfect retrieval.
        return torch.from_numpy(np.divide(2.*hit,den,out=np.zeros(len(den)),where=den>0))
    def report(self):
        return dict(width=self.width,resident_bytes=self.bits.nbytes+self.count.nbytes,bit_bytes=self.bits.nbytes)

class SpikeSetFusion:
    def __init__(self, cues, sets, weight=.25, floor=.8, gap=.1):
        if len(cues)!=len(sets) or not 0<=weight<=1 or not 0<=floor<=1 or not 0<=gap<=2:
            raise ValueError("invalid fusion policy")
        self.center=CenteredCertifiedIndex(cues);self.support=PackedSpikeSet(sets)
        self.weight=weight;self.floor=floor;self.gap=gap
    def select(self, cue, spikes):
        q=self.center.transform(cue);d=self.support.score(spikes);w=self.weight
        if q is None and w<1:return dict(identity=None,status="uncertain")
        for stage in (False,True):
            if w==1:lo=hi=approx=d
            else:
                lo,hi,approx=self.center.index._bounds(q,stage)
                lo=(1-w)*lo+w*d;hi=(1-w)*hi+w*d;approx=(1-w)*approx+w*d
            # Conservative FP64 rounding bound for rational Dice and fusion.
            lo=lo-2e-15;hi=hi+2e-15;i=int(approx.argmax());other=hi.clone();other[i]=-torch.inf
            yes=bool(lo[i]>=self.floor and lo[i]-other.max()>=self.gap)
            no=bool(hi.max()<self.floor)
            if yes or no or stage or w==1:
                return dict(identity=i if yes else None,status="accept" if yes else "reject" if no else "uncertain",refined=stage)
    def report(self):
        return dict(center=self.center.report(),support=self.support.report(),weight=self.weight,floor=self.floor,gap=self.gap)
