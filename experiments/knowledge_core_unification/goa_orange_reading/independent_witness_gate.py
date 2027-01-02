"""R31 independent positive/negative constructive witness gates."""
from __future__ import annotations
import numpy as np
from .joint_source_model import D,FACES,EPS,up,down,sum_up,square_box

def distinct_min_upper(upper):
    u=np.asarray(upper,np.float64);n=len(u)
    if u.shape!=(n,)or n<2 or not np.isfinite(u).all():raise ValueError('finite candidate bounds')
    first=int(np.argmin(u));tmp=u.copy();tmp[first]=np.inf;second=int(np.argmin(tmp))
    ids=np.full(n,first,int);ids[first]=second
    return ids,u[ids]

def center_gate(center_lower,center_upper):
    """False if at least one candidate cannot have positive R30 gap.
    A negative gate is NOT a winner prediction; continue acquisition.
    """
    L=np.asarray(center_lower,np.float64);H=np.asarray(center_upper,np.float64);m=len(L)
    if m%2 or not 4<=m<=256 or L.shape!=(m,)or H.shape!=(m,)or not np.isfinite(np.r_[L,H]).all()or (L>H).any():
        raise ValueError('bounded center interval inventory')
    n=m//2;ids,h=distinct_min_upper(H[n:])
    return bool(np.all(down(L[:n]-h)>0.))

def independent_witness_pairs(x,theta,rad,max_ref,center_lower,center_upper,lo,hi):
    """R27 identical independent coefficient guard; sufficient positive proof.
    Empty or partial pairs require exact R30 cross fallback.
    """
    x=np.asarray(x,np.float64);theta=np.asarray(theta,np.float64);rad=np.asarray(rad,np.float64);L=np.asarray(center_lower,np.float64);H=np.asarray(center_upper,np.float64);lo=np.asarray(lo,np.float64);hi=np.asarray(hi,np.float64);m=len(L)
    if not 4<=m<=256 or m%2 or x.shape!=(D,)or theta.shape!=(D*D+D,)or rad.shape!=(D+1,)or L.shape!=(m,)or H.shape!=(m,)or lo.shape!=(m,D)or hi.shape!=(m,D):raise ValueError('bounded compatible independent witness operands')
    if not np.isfinite(np.r_[x,theta,rad,max_ref,L,H,lo.ravel(),hi.ravel()]).all()or (rad<0).any()or (rad>1e6).any()or (L>H).any()or (lo>hi).any()or max(np.max(abs(x)),np.max(abs(theta)),np.max(abs(lo)),np.max(abs(hi)),float(max_ref))>1e6 or not 0<=max_ref<=1e6:raise ValueError('unsupported finite uncertainty operands')
    n=m//2;x1=float(sum_up(abs(x)));B=np.maximum(abs(lo),abs(hi));_,sqhi=square_box(lo,hi)
    indc=up(up(up(2*x1)*B)*rad[:-1]);indc=up(indc/D)
    indp=up(up(sum_up(sqhi)*rad[-1])/D);ind=up(sum_up(indc)+indp)
    feature=up(up(up(up(2*x1)*sum_up(B))+sum_up(sqhi))/D)
    gcoef=float(up(max(1.,float(np.max(abs(theta))),float(max_ref))*2**-40))
    ops=32+8*D*D;gamma=float(up((ops*EPS)/(1-ops*EPS)))
    z=up(gcoef*feature);r=up(gamma*np.maximum(1.,up(max_ref*feature)))
    guard=up(up(z+up(1.*r))+2**-100)
    IE=up(ind+guard);lower=down(L-IE);upper=up(H+IE)
    if not np.isfinite(np.r_[lower,upper]).all():raise ValueError('unbounded independent certificate')
    ids,h=distinct_min_upper(upper[n:]);gaps=down(lower[:n]-h)
    return tuple((i,int(ids[i]),float(gaps[i]))for i in range(n)if gaps[i]>0.)
