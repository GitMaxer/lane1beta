"""GEO09 readout-neutral continuous trajectory descriptors.

All paths are ordered, finite six-channel observations with explicit increasing
clock units. Piecewise-linear interpolation is an analysis of those observed
segments, not a reconstruction of missing data. Clock and arc-length coordinates
are separate: arc descriptors deliberately discard traversal timing, while
common displacement/length/duration remain explicit. No graph/native/HKB use.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib,json
import numpy as np
from .geometry import _finite,_readonly

GEOMETRY_MODES=('clock_chords','arc_chords','clock_multiscale','arc_multiscale','clock_arc_hybrid','segment_variation')
CONTROL_MODES=('endpoint_moments','covariance_variation','time_projection','raw_landmarks','raw_pca','raw_random')
EXPLORATORY_MODES=('clock_segment_centroids','arc_segment_centroids')
DIAGNOSTIC_MODES=('g15_area','g15_variation','g15_shuffled_area','raw_full')
PLANES=((0,1),(0,2),(1,2),(3,4),(3,5),(4,5))
RAW_GRID=32


@dataclass(frozen=True,eq=False)
class ObservedTrajectory:
    source_id:str
    source_group:str
    source_version:str
    times:np.ndarray
    signal:np.ndarray

    def __post_init__(self):
        if any(not isinstance(v,str) or not v.strip() for v in (self.source_id,self.source_group,self.source_version)):
            raise ValueError('exact source identity/group/version required')
        t=_finite(self.times,'observation times');x=_finite(self.signal,'observed trajectory')
        if t.ndim!=1 or x.shape!=(len(t),6) or len(t)<2 or np.any(np.diff(t)<=0):
            raise ValueError('need ordered explicit times and finite N×6 observed path')
        if not np.isfinite(t[-1]-t[0]):raise ValueError('unstable observation duration')
        object.__setattr__(self,'times',_readonly(t));object.__setattr__(self,'signal',_readonly(x))


def assert_actor_disjoint(*splits):
    groups=set();ids=set()
    for split in splits:
        g={x.source_group for x in split};e={x.source_id for x in split}
        if len(e)!=len(split) or groups.intersection(g) or ids.intersection(e):raise ValueError('actor/source leakage across independent splits')
        groups.update(g);ids.update(e)


def fit_digest(rows):
    h=hashlib.sha256()
    for r in rows:
        h.update(json.dumps([r.source_id,r.source_group,r.source_version,list(r.signal.shape)],separators=(',',':'),ensure_ascii=False).encode())
        h.update(np.asarray(r.times,dtype='<f8',order='C').tobytes());h.update(np.asarray(r.signal,dtype='<f8',order='C').tobytes())
    return h.hexdigest()


def common_features(x,t):
    length=float(np.sum(np.linalg.norm(np.diff(x,axis=0),axis=1)))
    out=np.r_[x[-1]-x[0],length,t[-1]-t[0]]
    return _finite(out,'trajectory common features')


def _parameter(x,t,kind):
    if kind=='clock':
        clock=(t-t[0])/(t[-1]-t[0])
        if np.any(np.diff(clock)<=0):raise ValueError('distinct observation times collapsed in normalized clock')
        return clock,x
    if kind!='arc':raise ValueError('unknown trajectory parameter')
    step=np.linalg.norm(np.diff(x,axis=0),axis=1);length=float(step.sum())
    if not np.isfinite(length):raise ValueError('nonfinite path length')
    if length==0:
        if np.any(x!=x[0]):raise ValueError('nonzero displacement below path resolution')
        return np.array([0.,1.]),np.stack((x[0],x[-1]))
    cumulative=np.r_[0.,np.cumsum(step)];s=cumulative/cumulative[-1]
    if np.any((step>0)&(np.diff(s)<=0)):raise ValueError('nonzero segment collapsed in cumulative arc')
    # zero-length pieces do not duplicate path position. Exact same points;
    # reject silently collapsed distinct adjacent coordinates.
    if np.any((step==0)&np.any(np.diff(x,axis=0)!=0,axis=1)):raise ValueError('distinct samples collapsed in arc parameter')
    keep=np.r_[True,np.diff(s)>0]
    if not keep[-1] and np.any(x[-1]!=x[np.flatnonzero(keep)[-1]]):raise ValueError('cumulative arc position collapsed')
    s,x=s[keep],x[keep]
    s[-1]=1.
    return s,x


def sample_path(x,t,positions,kind='clock'):
    u,z=_parameter(x,t,kind);positions=np.asarray(positions,float)
    if np.any(~np.isfinite(positions)) or np.any((positions<0)|(positions>1)):raise ValueError('path fractions must be finite in [0,1]')
    return np.stack([np.interp(positions,u,v) for v in z.T],axis=-1)


def _chord_contrasts(x,t,k,kind):
    p=sample_path(x,t,np.linspace(0,1,2*k+1),kind);d=np.diff(p,axis=0)
    # Disjoint adjacent half-segments with the same coordinate width.
    return (d[::2]-d[1::2]).ravel()


def _multiscale(x,t,k,kind):
    rows=[]
    for level in range(k):
        n=2**level;p=sample_path(x,t,np.linspace(0,1,2*n+1),kind);d=np.diff(p,axis=0)
        rows.append(np.sum(d[::2]-d[1::2],axis=0)/np.sqrt(n))
    return np.stack(rows)


def _segment_variation(x,t,k):
    u=(t-t[0])/(t[-1]-t[0]);v=np.vstack((np.zeros(6),np.cumsum(np.abs(np.diff(x,axis=0)),axis=0)))
    s=np.linspace(0,1,2*k+1);p=np.stack([np.interp(s,u,a) for a in v.T],axis=-1);d=np.diff(p,axis=0)
    return (d[::2]-d[1::2]).ravel()


def _legendre_projection(x,t,k):
    """Continuous signed moments degrees 1..k (non-DC), piecewise-linear path.

    Gauss-Legendre integration is exact for each interval's polynomial times
    linear segment to floating precision, not a subsample-count-dependent
    heuristic. Time is normalized; duration is a separate common coordinate.
    This is fixed offline projection, not HiPPO's online recurrence.
    """
    u=(t-t[0])/(t[-1]-t[0]);mid=(u[:-1]+u[1:])/2;half=np.diff(u)/2
    nodes,weights=np.polynomial.legendre.leggauss((k+3)//2)
    s=mid[:,None]+half[:,None]*nodes[None,:]
    fraction=(nodes+1)/2
    values=x[:-1,None,:]*(1-fraction[None,:,None])+x[1:,None,:]*fraction[None,:,None]
    basis=np.polynomial.legendre.legvander(2*s-1,k)[:,:,1:]
    coef=np.einsum('nqm,nqd,nq->md',basis,values,half[:,None]*weights[None,:])
    return (coef*np.sqrt(2*np.arange(1,k+1)+1)[:,None]).ravel()


def _segment_centroids(x,t,k,kind):
    """Disjoint exact piecewise-linear segment centroids in clock/arc measure.

    This retains local absolute position unlike pure chord contrasts. It was
    added as an explicitly exploratory variant after the initial HAPT pilot;
    it is not included in the equal-family CAL selection in this campaign.
    """
    u,z=_parameter(x,t,kind)
    integral=np.vstack((np.zeros(z.shape[1]),np.cumsum((z[:-1]+z[1:])*.5*np.diff(u)[:,None],axis=0)))
    boundaries=np.linspace(0,1,k+1);j=np.clip(np.searchsorted(u,boundaries,side='right')-1,0,len(u)-2)
    du=boundaries-u[j];frac=du/(u[j+1]-u[j]);point=z[j]+frac[:,None]*(z[j+1]-z[j])
    area=integral[j]+du[:,None]*(z[j]+point)*.5
    return (np.diff(area,axis=0)*k).ravel()


def _area(x):
    d=np.diff(x,axis=0);p=np.vstack((np.zeros(6),np.cumsum(d[:-1],axis=0)))
    return np.array([.5*np.sum(p[:,i]*d[:,j]-p[:,j]*d[:,i]) for i,j in PLANES])


def _extra(x,t,k,mode):
    if mode=='clock_chords':return _chord_contrasts(x,t,k,'clock')
    if mode=='arc_chords':return _chord_contrasts(x,t,k,'arc')
    if mode=='clock_multiscale':return _multiscale(x,t,k,'clock').ravel()
    if mode=='arc_multiscale':return _multiscale(x,t,k,'arc').ravel()
    if mode=='clock_arc_hybrid':
        if k==1:return (_multiscale(x,t,1,'clock')[0]+_multiscale(x,t,1,'arc')[0])/2
        a=_multiscale(x,t,(k+1)//2,'clock');b=_multiscale(x,t,k//2,'arc')
        return np.concatenate((a,b),axis=0).ravel()
    if mode=='segment_variation':return _segment_variation(x,t,k)
    if mode=='clock_segment_centroids':return _segment_centroids(x,t,k,'clock')
    if mode=='arc_segment_centroids':return _segment_centroids(x,t,k,'arc')
    if mode=='endpoint_moments':
        return np.concatenate((x.mean(0),x.std(0),np.ptp(x,axis=0),np.sum(np.abs(np.diff(x,axis=0)),axis=0))[:k])
    if mode=='covariance_variation':
        cov=np.cov(x.T);return np.concatenate((np.array([cov[i,j]for i,j in PLANES]),np.sum(np.abs(np.diff(x,axis=0)),axis=0),x.std(0),x.mean(0))[:k])
    if mode=='time_projection':return _legendre_projection(x,t,k)
    if mode=='raw_landmarks':return sample_path(x,t,(np.arange(k)+.5)/k,'clock').ravel()
    if mode in ('g15_area','g15_shuffled_area'):
        if k!=1:raise ValueError('G15 diagnostic exactly 14D')
        return _area(x)
    if mode=='g15_variation':
        if k!=1:raise ValueError('G15 diagnostic exactly 14D')
        return np.sum(np.abs(np.diff(x,axis=0)),axis=0)
    if mode=='raw_full':return sample_path(x,t,np.linspace(0,1,RAW_GRID),'clock').ravel()
    raise ValueError('unknown unprojected trajectory descriptor')


@dataclass(frozen=True,eq=False)
class TrajectoryEncoder:
    mode:str
    width:int
    scale:np.ndarray
    projection:np.ndarray|None
    source_version:str
    fit_sha256:str

    def __post_init__(self):
        if self.mode not in GEOMETRY_MODES+CONTROL_MODES+EXPLORATORY_MODES+DIAGNOSTIC_MODES:raise ValueError('unknown descriptor mode')
        if self.mode=='raw_full':
            if self.width!=8+RAW_GRID*6:raise ValueError('raw full diagnostic fixed width')
        elif self.width not in (14,32):raise ValueError('tested feature budgets 14 or 32')
        s=_finite(self.scale,'FIT channel scale')
        if s.shape!=(6,) or np.any(s<=0):raise ValueError('positive six-channel FIT scale required')
        object.__setattr__(self,'scale',_readonly(s))
        if self.mode in ('raw_pca','raw_random'):
            p=_finite(self.projection,'raw projection')
            if p.shape!=(RAW_GRID*6,self.width-8) or not np.allclose(p.T@p,np.eye(self.width-8),rtol=0,atol=2e-10):raise ValueError('orthonormal raw projection required')
            object.__setattr__(self,'projection',_readonly(p))
        elif self.projection is not None:raise ValueError('unexpected projection')
        if not isinstance(self.source_version,str) or not self.source_version.strip() or len(self.fit_sha256)!=64:raise ValueError('FIT source pin required')

    @classmethod
    def fit(cls,rows,mode,width,*,seed=0):
        rows=tuple(rows)
        if not rows or len({r.source_id for r in rows})!=len(rows) or len({r.source_version for r in rows})!=1:raise ValueError('unique FIT source identities/version required')
        scale=np.maximum(np.concatenate([r.signal for r in rows]).std(axis=0),1e-8)
        projection=None
        if mode in ('raw_pca','raw_random'):
            E=width-8
            if mode=='raw_random':
                projection=np.linalg.qr(np.random.default_rng(seed).normal(size=(RAW_GRID*6,E)),mode='reduced')[0]
            else:
                raw=np.stack([sample_path(r.signal/scale,r.times,np.linspace(0,1,RAW_GRID),'clock').ravel() for r in rows])
                _,s,vh=np.linalg.svd(raw-raw.mean(0),full_matrices=False)
                if len(s)<E or s[E-1]<=1e-12*max(s[0],1e-30):raise ValueError('unidentified FIT PCA rank')
                projection=vh[:E].T
        return cls(mode,width,scale,projection,rows[0].source_version,fit_digest(rows))

    @property
    def operator_numeric_nbytes(self):
        return self.scale.nbytes+(0 if self.projection is None else self.projection.nbytes)

    def encode(self,row:ObservedTrajectory,*,shuffle_seed=None):
        if row.source_version!=self.source_version:raise ValueError('stale trajectory encoder source version')
        x=row.signal/self.scale;t=row.times;common=common_features(x,t)
        # Keep identical common endpoint, original duration and length for the
        # order-shuffled control. Only candidate-extra trajectory order changes.
        if shuffle_seed is not None:
            v=x.copy()
            if len(v)>2:v[1:-1]=v[1:-1][np.random.default_rng(shuffle_seed).permutation(len(v)-2)]
            x=v
        if self.mode=='g15_shuffled_area' and shuffle_seed is None:raise ValueError('explicit deterministic shuffle seed required')
        if self.projection is not None:
            raw=sample_path(x,t,np.linspace(0,1,RAW_GRID),'clock').ravel();extra=raw@self.projection
        else:extra=_extra(x,t,(self.width-8)//6,self.mode)
        result=_finite(np.r_[common,extra],'trajectory feature')
        if result.shape!=(self.width,):raise ValueError('feature budget mismatch')
        return result


def device_invariant_channels(raw):
    """Fixed six scalar views shared by every cross-device comparator.

    Mean acceleration is a gravity proxy, not a true orientation. Phone/watch
    positions differ; these scalar channels do not claim device equivalence.
    """
    raw=_finite(raw,'inertial frame')
    if raw.ndim!=2 or raw.shape[1]!=6:raise ValueError('need accel+gyro paired frame')
    a,w=raw[:,:3],raw[:,3:];g=a.mean(0);norm=float(np.linalg.norm(g))
    if norm<1e-8:raise ValueError('unobservable gravity-relative axis')
    u=g/norm;az=a@u;wz=w@u
    return np.c_[np.linalg.norm(a,axis=1),az,np.linalg.norm(a-az[:,None]*u,axis=1),np.linalg.norm(w,axis=1),wz,np.linalg.norm(w-wz[:,None]*u,axis=1)]
