"""Bounded local SO(3) operators on explicit observed vector correspondences.

These are mathematical maps of supplied accelerometer vectors, not inferred
physical pose, HKB authority, a graph, or an intervention. No full Clifford.
"""
from dataclasses import dataclass
import time
import numpy as np

CUT=1e-4
LOCAL_RIDGES=(0.,.01,.1,1.)
LOCAL_MODES=('ordered_rotation','abelian_logsum','direct_procrustes','additive_mean','direct_affine','ordered_affine')
LOCAL_CONTROLS=tuple(m for m in LOCAL_MODES if m!='ordered_rotation')
LOCAL_RESERVED_BYTES=27*8
LOCAL_ACTIVE_BYTES={'ordered_rotation':27*8,'abelian_logsum':27*8,'reverse_rotation':27*8,'direct_procrustes':18*8,'additive_mean':9*8,'direct_affine':18*8,'ordered_affine':27*8}


def _rows(x):
    a=np.asarray(x,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]!=3 or not len(a) or not np.isfinite(a).all() or np.max(np.abs(a))>1e6:raise ValueError('invalid explicit vector rows')
    return a


def unit(v):
    x=np.asarray(v,dtype=np.float64)
    if x.shape[-1:]!=(3,) or not np.isfinite(x).all():raise ValueError('invalid vector')
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    if np.any(n<=1e-8):raise ValueError('unobservable zero direction')
    return x/n


def minimal_rotvec(a,b):
    x=unit(a);y=unit(b)
    if x.shape!=(3,) or y.shape!=(3,):raise ValueError('single explicit direction pair required')
    c=np.cross(x,y);s=float(np.linalg.norm(c));d=float(np.clip(x@y,-1.,1.));theta=float(np.arctan2(s,d))
    if theta>=np.pi-CUT:raise ValueError('ambiguous antipodal local rotation')
    return c*(theta/s) if s>1e-12 else c.copy()


def exp_rotvec(v):
    a=np.asarray(v,dtype=np.float64)
    if a.shape[-1:]!=(3,) or not np.isfinite(a).all() or np.max(np.abs(a))>10:raise ValueError('unsupported local rotvec')
    x,y,z=np.moveaxis(a,-1,0);k=np.zeros(a.shape[:-1]+(3,3));k[...,0,1]=-z;k[...,0,2]=y;k[...,1,0]=z;k[...,1,2]=-x;k[...,2,0]=-y;k[...,2,1]=x
    theta=np.linalg.norm(a,axis=-1);A=np.sinc(theta/np.pi);B=.5*np.sinc(theta/(2*np.pi))**2
    return np.eye(3)+A[...,None,None]*k+B[...,None,None]*(k@k)


def apply_rotvec(v,x):
    a=np.asarray(v,dtype=np.float64);b=np.asarray(x,dtype=np.float64)
    if a.shape!=b.shape or a.shape[-1:]!=(3,) or not np.isfinite(a).all() or not np.isfinite(b).all() or np.max(np.abs(a))>10:raise ValueError('incompatible bounded rotvec rows')
    theta=np.linalg.norm(a,axis=-1,keepdims=True);c=np.cross(a,b);return b+np.sinc(theta/np.pi)*c+.5*np.sinc(theta/(2*np.pi))**2*np.cross(a,c)


def log_rotation(r):
    a=np.asarray(r,dtype=np.float64)
    if a.shape!=(3,3) or not np.isfinite(a).all() or not np.allclose(a.T@a,np.eye(3),atol=2e-8,rtol=0) or abs(np.linalg.det(a)-1)>2e-8:raise ValueError('not a proper local rotation')
    s=.5*np.array([a[2,1]-a[1,2],a[0,2]-a[2,0],a[1,0]-a[0,1]]);n=float(np.linalg.norm(s));c=float(np.clip((np.trace(a)-1)/2,-1.,1.));theta=float(np.arctan2(n,c))
    if theta>=np.pi-CUT:raise ValueError('principal rotation log at cut locus')
    return s*(theta/n) if n>1e-12 else s.copy()


def proper_kabsch(x,y,lam=0.):
    a=_rows(x);b=_rows(y)
    if a.shape!=b.shape or not np.isfinite(lam) or lam<0:raise ValueError('invalid explicit paired vectors')
    m=b.T@a;scale=max(float(np.linalg.norm(m)/np.sqrt(3)),1e-12);u,s,vt=np.linalg.svd(m+lam*scale*np.eye(3));sign=1. if np.linalg.det(u@vt)>0 else -1.;R=(u*np.array([1.,1.,sign]))@vt
    return R,s,sign


def linear_map(x,y,lam=0.):
    a=_rows(x);b=_rows(y)
    if a.shape!=b.shape or not np.isfinite(lam) or lam<0:raise ValueError('invalid explicit paired vectors')
    if lam==0:return np.linalg.lstsq(a,b,rcond=1e-10)[0].T
    gram=a.T@a;pen=lam*max(float(np.trace(gram)/3),1e-12);return np.linalg.solve(gram+pen*np.eye(3),a.T@b+pen*np.eye(3)).T


def _local_gate(centered):
    rms=[float(np.sqrt(np.mean(np.sum(a*a,axis=1)))) for a in centered]
    if min(rms)<.05:return 'low_excitation',rms,[]
    ratios=[]
    for i,j in ((0,1),(1,2),(0,2)):
        _,s,sign=proper_kabsch(centered[i],centered[j]);ratio=float(s[1]/max(s[0],1e-12));ratios.append(ratio)
        if ratio<1e-3:return 'rank2_underexcited',rms,ratios
        if sign<0 and (s[1]-s[2])/max(s[0],1e-12)<1e-6:return 'proper_rotation_degenerate',rms,ratios
    try:
        for lam in LOCAL_RIDGES:
            log_rotation(proper_kabsch(centered[0],centered[1],lam)[0]);log_rotation(proper_kabsch(centered[1],centered[2],lam)[0])
    except ValueError:return 'rotation_log_cut',rms,ratios
    return None,rms,ratios


def _error(pred,target,scale):
    dif=pred-target;v=float(np.mean(np.sum(dif*dif,axis=1)));return dict(relative_mse=v/max(scale*scale,1e-12),vector_mse=v,scalar_mse=v/3)


def local_observed_transfer(segments):
    """Explicit 3×N×3 segment correspondence; target support is observed.

    Alternating support and held offset rows. Not a forecast. Shared local
    rank/cut gate and support means. All score arms use same held C rows.
    """
    a=np.asarray(segments,dtype=np.float64)
    if a.ndim!=3 or a.shape[0]!=3 or a.shape[2]!=3 or not 8<=a.shape[1]<=128 or not np.isfinite(a).all() or np.max(np.abs(a))>1e6:raise ValueError('invalid supplied three-segment observations')
    t=time.perf_counter_ns();support=a[:,::2,:];held=a[:,1::2,:];mu=support.mean(1);centered=support-mu[:,None,:];test=held-mu[:,None,:];reason,rms,ratios=_local_gate(centered);gate_ms=(time.perf_counter_ns()-t)/1e6;scale=rms[2]
    # Identity/additive and direct affine diagnostic for every case, including refused geometry.
    # Primary only uses common qualified subset; diagnostic denominator guarded for zero RMS.
    directdiag=_error(test[0],test[2],scale);affdiag=_error(test[0]@linear_map(centered[0],centered[2],.1).T,test[2],scale)
    if reason:return dict(qualified=False,reason=reason,rms=rms,rank2_ratios=ratios,gate_ms=gate_ms,held_rows=len(held[0]),additive_all_diagnostic=directdiag,direct_affine_all_diagnostic=affdiag)
    rows={}
    for lam in LOCAL_RIDGES:
        t=time.perf_counter_ns();r1=proper_kabsch(centered[0],centered[1],lam)[0];r2=proper_kabsch(centered[1],centered[2],lam)[0];r_direct=proper_kabsch(centered[0],centered[2],lam)[0];l1=log_rotation(r1);l2=log_rotation(r2);ordered=r2@r1;reverse=r1@r2;abelian=exp_rotvec(l1+l2);rot_ms=(time.perf_counter_ns()-t)/1e6
        t=time.perf_counter_ns();e1=linear_map(centered[0],centered[1],lam);e2=linear_map(centered[1],centered[2],lam);ed=linear_map(centered[0],centered[2],lam);lin_ms=(time.perf_counter_ns()-t)/1e6
        mats=dict(ordered_rotation=ordered,abelian_logsum=abelian,reverse_rotation=reverse,direct_procrustes=r_direct,additive_mean=np.eye(3),direct_affine=ed,ordered_affine=e2@e1);rr={}
        for name,m in mats.items():
            t=time.perf_counter_ns();p=test[0]@m.T;err=_error(p,test[2],scale);query_ms=(time.perf_counter_ns()-t)/1e6;rr[name]=dict(**err,query_ms=query_ms,active_numeric_bytes=LOCAL_ACTIVE_BYTES[name],reserved_numeric_bytes=LOCAL_RESERVED_BYTES)
        rows[str(lam)]=dict(rows=rr,noncommutator_frobenius=float(np.linalg.norm(ordered-reverse)),rotor_angles=[float(np.linalg.norm(l1)),float(np.linalg.norm(l2))],rotation_family_fit_ms=rot_ms,linear_family_fit_ms=lin_ms)
    return dict(qualified=True,reason=None,rms=rms,rank2_ratios=ratios,gate_ms=gate_ms,held_rows=len(held[0]),rows=rows,additive_all_diagnostic=directdiag,direct_affine_all_diagnostic=affdiag)
