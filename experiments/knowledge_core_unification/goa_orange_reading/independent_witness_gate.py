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
    m=len(center_lower)
    if not 4<=m<=256 or m%2:raise ValueError('bounded equal center inventory')
    return rectangular_center_gate(center_lower,center_upper,tuple(range(m//2)))

def _rect_scope(total,ids):
    m=len(ids);n=total-m
    if type(ids)is not tuple or not 1<=m<=n<=128 or n<2 or any(type(i)is not int or not 0<=i<n for i in ids)or tuple(sorted(set(ids)))!=ids:raise ValueError('explicit rectangular candidate scope')
    return m,n

def rectangular_center_gate(center_lower,center_upper,worst_ids):
    L=np.asarray(center_lower,np.float64);H=np.asarray(center_upper,np.float64);total=len(L);m,n=_rect_scope(total,worst_ids)
    if L.shape!=(total,)or H.shape!=(total,)or not np.isfinite(np.r_[L,H]).all()or (L>H).any():
        raise ValueError('bounded center interval inventory')
    ids,h=distinct_min_upper(H[m:]);h=h[list(worst_ids)]
    return bool(np.all(down(L[:m]-h)>0.))

def independent_witness_pairs(x,theta,rad,max_ref,center_lower,center_upper,lo,hi):
    """R27 identical independent coefficient guard; sufficient positive proof.
    Empty or partial pairs require exact R30 cross fallback.
    """
    total=len(center_lower)
    if not 4<=total<=256 or total%2:raise ValueError('bounded equal independent inventory')
    return rectangular_independent_pairs(x,theta,rad,max_ref,center_lower,center_upper,lo,hi,tuple(range(total//2)))

def rectangular_independent_pairs(x,theta,rad,max_ref,center_lower,center_upper,lo,hi,worst_ids):
    x=np.asarray(x,np.float64);theta=np.asarray(theta,np.float64);rad=np.asarray(rad,np.float64);L=np.asarray(center_lower,np.float64);H=np.asarray(center_upper,np.float64);lo=np.asarray(lo,np.float64);hi=np.asarray(hi,np.float64);m=len(L);w,n=_rect_scope(m,worst_ids)
    if x.shape!=(D,)or theta.shape!=(D*D+D,)or rad.shape!=(D+1,)or L.shape!=(m,)or H.shape!=(m,)or lo.shape!=(m,D)or hi.shape!=(m,D):raise ValueError('bounded compatible independent witness operands')
    if not np.isfinite(np.r_[x,theta,rad,max_ref,L,H,lo.ravel(),hi.ravel()]).all()or (rad<0).any()or (rad>1e6).any()or (L>H).any()or (lo>hi).any()or max(np.max(abs(x)),np.max(abs(theta)),np.max(abs(lo)),np.max(abs(hi)),float(max_ref))>1e6 or not 0<=max_ref<=1e6:raise ValueError('unsupported finite uncertainty operands')
    x1=float(sum_up(abs(x)));B=np.maximum(abs(lo),abs(hi));_,sqhi=square_box(lo,hi)
    indc=up(up(up(2*x1)*B)*rad[:-1]);indc=up(indc/D)
    indp=up(up(sum_up(sqhi)*rad[-1])/D);ind=up(sum_up(indc)+indp)
    feature=up(up(up(up(2*x1)*sum_up(B))+sum_up(sqhi))/D)
    gcoef=float(up(max(1.,float(np.max(abs(theta))),float(max_ref))*2**-40))
    ops=32+8*D*D;gamma=float(up((ops*EPS)/(1-ops*EPS)))
    z=up(gcoef*feature);r=up(gamma*np.maximum(1.,up(max_ref*feature)))
    guard=up(up(z+up(1.*r))+2**-100)
    IE=up(ind+guard);lower=down(L-IE);upper=up(H+IE)
    if not np.isfinite(np.r_[lower,upper]).all():raise ValueError('unbounded independent certificate')
    ids,h=distinct_min_upper(upper[w:]);h=h[list(worst_ids)];gaps=down(lower[:w]-h)
    return tuple((i,int(ids[i]),float(gaps[r]))for r,i in enumerate(worst_ids)if gaps[r]>0.)
