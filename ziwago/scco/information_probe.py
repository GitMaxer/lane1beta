"""I-05 offline training-only calibration of the diagnostic BSSC graph.
No host mutation, no target IDs, no test observations, no production switch.
"""
from dataclasses import dataclass
import numpy as np
from .core import Edge

@dataclass(frozen=True)
class Calibration:
    weights: tuple
    release_q20: tuple
    threshold_q80: float
    selected: tuple


def calibrate(spikes, zone_state, ports, *, cap=3.0):
    """Use training observations only. Rank source variance within each zone.
    Compensate low release conservatively with bounded fixed conductances.
    ATP/ADO qualification is unchanged at execution time.
    """
    x=np.asarray(spikes); c=np.asarray(zone_state,dtype=float)
    if x.ndim!=3 or not len(x) or not np.all((x==0)|(x==1)):
        raise ValueError('binary training [tick,zone,source] required')
    t,z,w=x.shape
    if c.shape!=(t,z,3) or not np.isfinite(c).all() or np.any((c[:,:,0]<0)|(c[:,:,0]>1)) or np.any(c[:,:,1]<0):
        raise ValueError('invalid training chemistry')
    if type(ports) is not int or not 1<=ports<=z*w or not np.isfinite(cap) or not 1.35<=cap<=3.0:
        raise ValueError('invalid calibration budget')
    release=c[:,:,0]/(1+(c[:,:,1]/.35)**2)
    q=np.quantile(release,.20,axis=0); th=float(np.quantile(1+.25*c[:,:,1],.80))
    weights=np.clip(1.08*th/np.maximum(q,1e-6),1.35,cap)
    rate=x.mean(axis=0); variance=rate*(1-rate)
    order=[np.lexsort((np.arange(w),-variance[i])) for i in range(z)]
    selected=tuple(int((i%z)*w+order[i%z][i//z]) for i in range(ports))
    return Calibration(tuple(map(float,weights)),tuple(map(float,q)),th,selected)


def graph(cal,width,zones,ports,*,selected=False):
    if len(cal.weights)!=zones or not 1<=ports<=width or len(cal.selected)<ports:
        raise ValueError('incompatible graph dimensions')
    if selected:
        return [Edge(s,i,cal.weights[s//width]) for i,s in enumerate(cal.selected[:ports])]
    return [Edge(z*width+i,i,cal.weights[z]) for z in range(zones) for i in range(ports)]


def buffered_actuation(act, *, alpha=1.0):
    """Exploratory bounded receptor transfer curve, NOT host chemistry.
    r' = r + alpha*r*(1-r), preserving endpoints and monotonicity on [0,1].
    The input is the authoritative actuation for the present tick only.
    """
    from .chemistry import Actuation
    r=np.asarray(act.release,dtype=float)
    if not np.isfinite(alpha) or not 0<=alpha<=1 or not np.isfinite(r).all() or np.any((r<0)|(r>1)):
        raise ValueError('invalid buffered release')
    return Actuation(act.tick,r+alpha*r*(1-r),*(np.array(getattr(act,k),copy=True) for k in ('excitation','inhibition','coincidence','threshold')))
