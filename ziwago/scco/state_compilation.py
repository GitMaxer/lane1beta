"""I-24: source selection across calibration chemistry and bounded local reserve.
No host writes, target labels, episode IDs or additional clock. Diagnostic only.
"""
from dataclasses import dataclass
import numpy as np
from .chemistry import Actuation
from .core import Edge

@dataclass(frozen=True)
class SourcePlan:
    sources: tuple
    quotas: tuple
    mode: str
    weight: float
    bands: int
    rates: tuple

    def wiring(self, width, populations):
        if type(width) is not int or width<1 or type(populations) is not int or populations<len(self.sources) or any(s//width>=len(self.quotas) for s in self.sources):
            raise ValueError('incompatible dimensions')
        return tuple(Edge(s,j,self.weight) for j,s in enumerate(self.sources)), np.r_[np.array(self.sources)//width,np.arange(populations-len(self.sources))%len(self.quotas)]


def select_sources(spikes, release, ports, *, mode='stable', bands=3, weight=3.):
    """Equal per-zone quotas for all policies; rank variance or worst-band variance.
    Strata have equal counts, sorted by release; ties use chronological order.
    No guarantee of information or of generalization outside calibration.
    """
    x=np.asarray(spikes);r=np.asarray(release,dtype=float)
    if x.ndim!=3 or not all(x.shape) or not np.all((x==0)|(x==1)):
        raise ValueError('binary calibration [tick,zone,source]')
    t,z,w=x.shape
    if r.shape!=(t,z) or not np.all(np.isfinite(r)&(r>=0)&(r<=1)) or type(ports) is not int or not z<=ports<=z*w or type(bands) is not int or not 2<=bands<=8 or t<bands or mode not in ('variance','stable') or not np.isfinite(weight) or not 1<=weight<=3:
        raise ValueError('invalid calibration policy')
    quotas=tuple(ports//z+int(i<ports%z) for i in range(z));selected=[];rates=[]
    for i,k in enumerate(quotas):
        bins=np.array_split(np.argsort(r[:,i],kind='stable'),bands)
        p=np.stack([x[b,i].mean(0) for b in bins]);v=p*(1-p);mean=x[:,i].mean(0)
        score=mean*(1-mean) if mode=='variance' else v.min(0)+.1*v.mean(0)
        for s in sorted(np.lexsort((np.arange(w),-score))[:k].tolist()):
            selected.append(i*w+s);rates.append(tuple(map(float,p[:,s])))
    return SourcePlan(tuple(selected),quotas,mode,float(weight),bands,tuple(rates))


def receptor_reserve(act, *, weight=3., gain_cap=2.5, margin=1.1):
    """Bounded threshold-aware gain on release only, same-zone unitary edges.
    r <= r' <= min(1,gain_cap*r), so no transmission can arise at r=0.
    Not actual ATP replenishment; no change to threshold or host chemistry.
    """
    r=np.asarray(act.release,dtype=float);th=np.asarray(act.threshold,dtype=float)
    if r.ndim!=1 or not len(r) or th.shape!=r.shape or not np.all(np.isfinite(r)&(r>=0)&(r<=1)) or not np.all(np.isfinite(th)&(th>0)) or not np.isfinite(weight) or weight<=0 or not np.isfinite(gain_cap) or not 1<=gain_cap<=3 or not np.isfinite(margin) or not 1<=margin<=1.5:
        raise ValueError('invalid reserve policy')
    effective=np.maximum(r,np.minimum(np.minimum(1.,gain_cap*r),margin*th/weight))
    values=[effective]+[np.array(getattr(act,k),copy=True) for k in ('excitation','inhibition','coincidence','threshold')]
    for a in values:a.setflags(write=False)
    return Actuation(act.tick,*values)
