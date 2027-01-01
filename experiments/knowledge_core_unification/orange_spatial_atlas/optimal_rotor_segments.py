"""A56 globally optimal discrete segmentation of an observed SO(3) path.

For fixed endpoints a,b interpolate along shortest SO(3) geodesic, evaluated
at original sample indices. Additive squared-geodesic path error permits
dynamic programming over boundaries. Optimal among these source samples,
NOT over arbitrary continuous interpolants or future motion. Qualification
is separately measured after the actual FP32 wire roundtrip.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from .adaptive_rotor_segments import SegmentPath,relative
from .geometry import immutable

def costs(p,times=None,*,time_weight=False):
    # Bound work explicitly. 129 samples in the main WISDM experiment.
    if not isinstance(p,Rotation) or not 2<=len(p)<=257 or p[0].magnitude()>1e-10:
        raise ValueError("bounded path starting at identity")
    q=p.as_quat();n=len(q)-1
    if type(time_weight)is not bool:raise ValueError("explicit quadrature selection")
    t=np.arange(n+1,dtype=float)if times is None else np.asarray(times,dtype=float)
    if t.shape!=(n+1,)or not np.isfinite(t).all()or np.any(np.diff(t)<=0):raise ValueError("strict chronological samples")
    tt=np.diff(t);weights=np.r_[tt[0]/2,(tt[:-1]+tt[1:])/2,tt[-1]/2];weights*=len(t)/weights.sum()
    sse=np.full((n+1,n+1),np.inf);mx=sse.copy()
    for a in range(n):
        b=np.arange(a+1,n+1);L=b-a;T=np.arange(1,n-a+1)
        frac=(t[a+1:]-t[a])[None,:]/(t[b]-t[a])[:,None];mask=T[None,:]<=L[:,None]
        # Align the endpoint sign to shortest geodesic. At exact pi the
        # orientation geodesic is not unique: use the same local SciPy
        # rotvec convention as SegmentPath to choose the axis.
        end=q[b].copy();dot=end@q[a];sign=np.where(dot<0,-1.,1.)
        ambiguous=np.flatnonzero(abs(dot)<1e-12)
        for k in ambiguous:
            r=relative(p,a,int(b[k]));v=r.as_rotvec()
            target=(Rotation.from_rotvec(v)*p[a]).as_quat()
            sign[k]=1. if target@end[k]>=0 else -1.
        end*=sign[:,None];cos=np.clip(end@q[a],-1.,1.);ang=np.arccos(cos);den=np.sin(ang)
        f=np.minimum(frac,1.);w0=np.empty_like(f);w1=np.empty_like(f)
        small=den<1e-8;reg=~small
        w0[small]=1-f[small];w1[small]=f[small]
        w0[reg]=np.sin((1-f[reg])*ang[reg,None])/den[reg,None]
        w1[reg]=np.sin(f[reg]*ang[reg,None])/den[reg,None]
        pred=w0[...,None]*q[a]+w1[...,None]*end[:,None,:]
        pred/=np.linalg.norm(pred,axis=2,keepdims=True)
        cross=np.abs(np.sum(pred*q[a+1:][None,:,:],axis=2))
        err=2*np.arccos(np.clip(cross,0.,1.))
        # Segment endpoints match exactly; count each intermediate sample once.
        err[~mask]=0.;err[np.arange(len(b)),L-1]=0.
        sse[a,b]=np.sum(err*err*(weights[a+1:][None,:]if time_weight else 1.),axis=1);mx[a,b]=np.max(err,axis=1)
    return sse,mx

@dataclass(frozen=True)
class Plan:
    scores:np.ndarray
    predecessors:np.ndarray
    max_error:float|None
    def ends(self,k):
        if type(k)is not int or not 1<=k<len(self.scores)or not np.isfinite(self.scores[k]):raise ValueError("no feasible segmentation")
        out=[];b=self.predecessors.shape[1]-1
        for j in range(k,0,-1):
            out.append(b);b=int(self.predecessors[j,b])
        if b!=0:raise ValueError("invalid plan")
        return tuple(reversed(out))

def solve(sse,mx,max_segments,*,max_error=None):
    s=np.asarray(sse,dtype=float);m=np.asarray(mx,dtype=float)
    if s.ndim!=2 or s.shape[0]!=s.shape[1]or s.shape!=m.shape or not 2<=len(s)<=257 or np.isnan(s).any()or np.isnan(m).any()or np.any(s<0)or np.any(m<0):raise ValueError("bounded nonnegative segment costs")
    n=len(s)-1
    if type(max_segments)is not int or not 1<=max_segments<=n:raise ValueError("bounded segment budget")
    if max_error is not None and (not np.isfinite(max_error)or max_error<0):raise ValueError("finite max error")
    # Ignore any lower triangular or diagonal entries irrespective of input.
    C=np.where(np.triu(np.ones(s.shape,dtype=bool),k=1),s,np.inf)
    if max_error is not None:C=np.where(m<=max_error,C,np.inf)
    dp=np.full((max_segments+1,n+1),np.inf)
    back=np.full(dp.shape,-1,dtype=np.int32);dp[0,0]=0
    for k in range(1,max_segments+1):
        a=dp[k-1,:,None]+C
        j=np.argmin(a,axis=0);v=a[j,np.arange(n+1)]
        dp[k]=v;back[k,np.isfinite(v)]=j[np.isfinite(v)]
    return Plan(immutable(dp[:,-1]),np.frombuffer(back.tobytes(),dtype=back.dtype).reshape(back.shape),max_error)

def encode_plan(p,plan,k):
    ends=plan.ends(k);a=(0,)+ends[:-1]
    q=np.stack([relative(p,i,j).as_quat()for i,j in zip(a,ends)])
    return SegmentPath(ends,q,len(p)-1)

def wire_error(p,code):
    # Actual FP32 representation, including accumulation of rotor errors.
    w=SegmentPath(code.ends,code.rotors.astype(np.float32),code.samples)
    d=(w.reconstruct()*p.inv()).magnitude()
    return dict(rmse=float(np.sqrt(np.mean(d*d))),max=float(d.max()),endpoint=float(d[-1]),bytes=w.payload_bytes_fp32)

def qualified(p,plan,*,rms=.15,max_error=.35,endpoint=1e-5):
    if any(not np.isfinite(x)or x<0 for x in (rms,max_error,endpoint)):raise ValueError("finite tolerance")
    # Exact error of the represented candidate is checked, not assumed
    # from the optimized double-precision objective.
    for k,s in enumerate(plan.scores[1:],1):
        if not np.isfinite(s)or s>len(p)*rms*rms:continue
        code=encode_plan(p,plan,k);e=wire_error(p,code)
        if e['rmse']<=rms and e['max']<=max_error and e['endpoint']<=endpoint:
            return code,e
    return None,None
