"""R30 exact cross-block slice of R27 combined pair gaps, no authority."""
from __future__ import annotations
import numpy as np
from .joint_source_model import D,FACES,EPS,up,down,sum_up,square_box

def cross_witness_gaps(x,theta,rad,max_ref,center_lower,center_upper,facet_width,lo,hi):
    """Same outward arithmetic as combined_bounds, only high→low cross.

    Rows [0,n) are hypothetical worst completions; [n,2n) are best.
    Cross diagonal i→i is retained for exact matrix parity, but caller
    excludes same candidate identity. All 2n inputs explicitly available.
    """
    m=len(center_lower)
    if not 4<=m<=256 or m%2:raise ValueError('bounded equal cross geometry')
    return rectangular_witness_gaps(x,theta,rad,max_ref,center_lower,center_upper,facet_width,lo,hi,m//2)

def rectangular_witness_gaps(x,theta,rad,max_ref,center_lower,center_upper,facet_width,lo,hi,worst_count):
    """Exact same R30 operations, m hypothetical worst rows and n best rows."""
    x=np.asarray(x,np.float64);theta=np.asarray(theta,np.float64);rad=np.asarray(rad,np.float64)
    L=np.asarray(center_lower,np.float64);H=np.asarray(center_upper,np.float64);m=len(L)
    lo=np.asarray(lo,np.float64);hi=np.asarray(hi,np.float64);fw=np.asarray(facet_width,np.float64)
    if type(worst_count)is not int or not 1<=worst_count<=128 or not 2<=m-worst_count<=128 or worst_count>m-worst_count or x.shape!=(D,)or theta.shape!=(D*D+D,)or rad.shape!=(D+1,)or lo.shape!=(m,D)or hi.shape!=(m,D)or H.shape!=(m,)or fw.shape!=(m,FACES):
        raise ValueError('bounded compatible cross uncertainty arrays')
    if not np.isfinite(np.r_[x,theta,rad,max_ref,L,H,lo.ravel(),hi.ravel(),fw.ravel()]).all()or (rad<0).any()or (rad>1e6).any()or (fw<0).any()or (L>H).any()or (lo>hi).any()or max(np.max(abs(x)),np.max(abs(theta)),np.max(abs(lo)),np.max(abs(hi)),float(max_ref))>1e6 or not 0<=max_ref<=1e6:raise ValueError('unsupported finite uncertainty operands')
    n=worst_count;x1=float(sum_up(abs(x)));B=np.maximum(abs(lo),abs(hi));sqlo,sqhi=square_box(lo,hi)
    dlo=down(lo[:n,None,:]-hi[None,n:,:]);dhi=up(hi[:n,None,:]-lo[None,n:,:]);diff=np.maximum(abs(dlo),abs(dhi))
    qlo=down(sqlo[:n,None,:]-sqhi[None,n:,:]);qhi=up(sqhi[:n,None,:]-sqlo[None,n:,:]);sqdiff=np.maximum(abs(qlo),abs(qhi))
    c=up(up(up(2*x1)*diff)*rad[:-1]);c=up(c/D)
    cp=up(up(sum_up(sqdiff)*rad[-1])/D);C=np.concatenate((c,cp[...,None]),axis=-1)
    indc=up(up(up(2*x1)*B)*rad[:-1]);indc=up(indc/D)
    indp=up(up(sum_up(sqhi)*rad[-1])/D);ind=up(sum_up(indc)+indp)
    feature=up(up(up(up(2*x1)*sum_up(B))+sum_up(sqhi))/D)
    pair_feature=up(feature[:n,None]+feature[None,n:])
    gcoef=float(up(max(1.,float(np.max(abs(theta))),float(max_ref))*2**-40))
    ops=32+8*D*D;gamma=float(up((ops*EPS)/(1-ops*EPS)))
    def guard(f,pair=False):
        z=up(gcoef*f);r=up(gamma*np.maximum(1.,up(max_ref*f)))
        return up(up(z+up((2. if pair else 1.)*r))+2**-100)
    E=up(sum_up(C)+guard(pair_feature,True));IE=up(ind+guard(feature))
    lower=down(L-IE);upper=up(H+IE)
    gap=down(down(L[:n,None]-H[None,n:])-E)
    gap=np.maximum(gap,down(lower[:n,None]-upper[None,n:]))
    if not np.isfinite(np.r_[lower,upper,gap.ravel()]).all():raise ValueError('unbounded cross score certificate')
    return gap
