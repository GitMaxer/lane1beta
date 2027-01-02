"""Conservative conditional interval propagation on product simplex geometry.

Each facet coordinate comes from a 3-way HKB simplex. Its triangle inequalities
and declared overlap ±epsilon (componentwise superset of L2 hypothesis) bound
possible coordinates without filling unknowns. Directed interval updates use
outward numerical slack; not a formal machine interval proof. Intersect the
coarse axis box distance with existing orthogonal-ball bounds. A bounded pass
budget yields weaker (never intentionally narrower-than-feasible) intervals.
"""
from dataclasses import dataclass
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .partial_distance import bounds,DistanceInterval

@dataclass(frozen=True)
class SimplexBound:
    distance:DistanceInterval
    lower_coordinate:tuple[float,...]
    upper_coordinate:tuple[float,...]
    passes:int
    updates:int


def simplex_distance(basis,origin,overlap,query,*,epsilon,max_passes=8):
    Q=np.asarray(basis,dtype=np.float64);o=np.asarray(origin,dtype=np.float64);z=np.asarray(overlap,dtype=np.float64);x=np.asarray(query,dtype=np.float64)
    if Q.ndim!=2 or Q.shape[1]%2 or type(max_passes)is not int or not 1<=max_passes<=64:raise ValueError('bounded facet width and iteration budget required')
    D=Q.shape[1];r=float(np.sqrt(D/3.));old=bounds(Q,o,z,x,radius=r,epsilon=epsilon)
    C=np.zeros((3*(D//2),D));b=np.full(len(C),1/3)
    for i in range(D//2):C[3*i:3*i+3,2*i:2*i+2]=-_SIMPLEX
    u=Q@o+z;C=np.concatenate((C,Q,-Q));b=np.r_[b,u+epsilon,-u+epsilon]
    lo=np.tile(np.min(_SIMPLEX,axis=0),D//2)-1e-12;hi=np.tile(np.max(_SIMPLEX,axis=0),D//2)+1e-12
    if np.any(x.reshape(-1,2)@_SIMPLEX.T+1/3 < -2e-10):raise ValueError('query outside observed simplex domain')
    updates=0;passes=0
    for _ in range(max_passes):
        prevlo=lo.copy();prevhi=hi.copy();passes+=1
        for row,limit in zip(C,b):
            v=np.minimum(row*lo,row*hi);total=np.sum(v,dtype=np.longdouble)
            slack=2e-12*(1+abs(limit)+np.sum(np.abs(v)))
            if total>limit+slack:raise ValueError('conditional overlap incompatible with simplex box')
            nz=np.abs(row)>1e-12
            # Reuse the pre-update lower bound on every other coordinate;
            # individual simultaneous updates remain conservative.
            rhs=np.asarray(np.longdouble(limit+slack)-total+v,dtype=np.float64)
            candidates=np.divide(rhs,row,out=np.zeros(D),where=nz)
            pos=nz&(row>0);neg=nz&(row<0)
            nh=np.where(pos,np.minimum(hi,candidates+1e-12*np.maximum(1.,np.abs(candidates))),hi)
            nl=np.where(neg,np.maximum(lo,candidates-1e-12*np.maximum(1.,np.abs(candidates))),lo)
            if np.any(nl>nh+2e-12):raise ValueError('conditional simplex bounds inconsistent')
            # Never turn near-roundoff overlap into false empty geometry.
            close=nl>nh
            if np.any(close):
                mn=np.minimum(nl[close],nh[close]);mx=np.maximum(nl[close],nh[close]);nl[close]=mn-2e-12;nh[close]=mx+2e-12
            updates+=int(np.sum(nl>lo)+np.sum(nh<hi));lo,hi=nl,nh
        if max(np.max(np.abs(lo-prevlo)),np.max(np.abs(hi-prevhi)))<1e-11:break
    low=float(np.sum(np.maximum(0.,np.maximum(lo-x,x-hi))**2));high=float(np.sum(np.maximum((lo-x)**2,(hi-x)**2)));margin=2e-11*max(1.,high)
    dl=max(old.lower,low-margin,0.);dh=min(old.upper,high+margin)
    if dl>dh+margin:raise ValueError('incompatible conditional bounds')
    return SimplexBound(DistanceInterval(float(min(dl,dh)),float(max(dl,dh)),old.unknown_rank,old.epsilon),tuple(map(float,lo)),tuple(map(float,hi)),passes,updates)
