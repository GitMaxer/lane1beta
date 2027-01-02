"""Acceleration-only time-domain role geometry across independent source corpora."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib,zipfile
from pathlib import Path
import numpy as np
from .predictive_geometry_uncertainty import group_weights

MHEALTH_SHA='16ad0ce709f3f00df18f348610d15bce0884b79e2143f57f446493673f02b8e0'
PAMAP2_SHA='6c2282b5b52775cd0588d450d10a315260c94fa3228b9fe453f48c47fda106f4'
MHEALTH_MAP={3:1,2:2,1:3,4:4,11:5,9:6}
PAMAP2_MAP={k:k for k in (1,2,3,4,5,6,7,9,10,11,12,13,16,17,18,19,20,24)}
MHEALTH_COLS=(0,1,2,5,6,7,14,15,16,23)
PAMAP2_COLS=(0,1,21,22,23,38,39,40,4,5,6)
G=9.80665


def filehash(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as f:
        while b:=f.read(1<<20):h.update(b)
    return h.hexdigest()


def acceleration_descriptor(x):
    a=np.asarray(x,float)
    if a.ndim!=2 or a.shape[1]!=3 or len(a)<2 or not np.isfinite(a).all():raise ValueError("finite measured acceleration")
    a=a/G;norm=np.linalg.norm(a,axis=1);m=a.mean(0);d=a-m
    cov=d.T@d/len(d);v=np.maximum(np.linalg.eigvalsh(cov),0)
    return np.log1p([norm.mean(),norm.std(),np.linalg.norm(m),np.sqrt(np.mean(np.sum(d*d,1))),np.sqrt(v[-1]),np.sqrt(v[0]+v[1])])


@dataclass(frozen=True)
class Cohort:
    actor:np.ndarray
    activity:np.ndarray
    start:np.ndarray
    current:np.ndarray
    future:np.ndarray

    def __post_init__(self):
        n=len(self.actor)
        for k,shape,dtype in (('actor',(n,),np.int64),('activity',(n,),np.int64),('start',(n,),float),('current',(n,3,6),float),('future',(n,3,6),float)):
            v=np.array(getattr(self,k),dtype,copy=True)
            if v.shape!=shape or not np.isfinite(v).all():raise ValueError("paired actor/time role inventory")
            v.flags.writeable=False;object.__setattr__(self,k,v)
        if not n:raise ValueError("empty cohort")
        if len(set(zip(self.actor.tolist(),self.activity.tolist(),self.start.tolist())))!=n:raise ValueError("duplicate source window")

    def subset(self,mask):
        return Cohort(*(getattr(self,k)[mask]for k in ('actor','activity','start','current','future')))

    def role_views(self,target):
        if target not in (0,1,2):raise ValueError("explicit target slot")
        roles=tuple(j for j in (0,1,2)if j!=target)
        return self.current[:,roles,:].reshape(-1,12),self.future[:,target,:],roles


def windows(acc,labels,fs,mapper,timestamps=None):
    a=np.asarray(acc,float);labels=np.asarray(labels)
    if a.ndim!=3 or a.shape[1:]!=(3,3)or labels.shape!=(len(a),)or fs not in (50,100):raise ValueError("role samples and nominal physical time")
    t=np.arange(len(a),dtype=float)/fs if timestamps is None else np.asarray(timestamps,float)
    if t.shape!=(len(a),):raise ValueError("sample time shape")
    valid=np.isfinite(a).all((1,2))&np.isfinite(t)&np.isfinite(labels)
    breaks=(labels[1:]!=labels[:-1])|(~valid[1:])|(~valid[:-1])|(abs(np.diff(t)-1/fs)>1e-3)
    edges=np.r_[0,np.flatnonzero(breaks)+1,len(a)]
    starts={}
    for lo,hi in zip(edges,edges[1:]):
        if not valid[lo] or labels[lo] not in mapper:continue
        k=mapper[int(labels[lo])]
        starts.setdefault(k,[]).extend(range(lo,hi-2*fs+1,2*fs))
    out=[]
    for k,irows in sorted(starts.items()):
        if len(irows)<4:continue
        for i in np.asarray(irows)[np.linspace(0,len(irows)-1,4,dtype=int)]:
            cur=a[i:i+fs];future=a[i+fs:i+2*fs]
            c=np.stack([acceleration_descriptor(cur[:,j,:])for j in range(3)])
            f=np.stack([acceleration_descriptor(future[:,j,:])for j in range(3)])
            out.append((k,float(t[i]),c,f))
    return out


def load_mhealth(path):
    if filehash(path)!=MHEALTH_SHA:raise ValueError("official MHEALTH archive hash")
    rows=[]
    with zipfile.ZipFile(path)as z:
        for actor in range(1,11):
            with z.open(f'MHEALTHDATASET/mHealth_subject{actor}.log')as f:
                d=np.loadtxt(f,usecols=MHEALTH_COLS)
            rows.extend((actor,*r)for r in windows(d[:,:9].reshape(-1,3,3),d[:,9],50,MHEALTH_MAP))
    return from_rows(rows)


def load_pamap2(path):
    if filehash(path)!=PAMAP2_SHA:raise ValueError("official original PAMAP2 archive hash")
    rows=[]
    with zipfile.ZipFile(path)as z:
        for actor in range(101,110):
            with z.open(f'PAMAP2_Dataset/Protocol/subject{actor}.dat')as f:
                d=np.loadtxt(f,usecols=PAMAP2_COLS)
            # np.loadtxt preserves requested column order; timestamp/label first.
            rows.extend((actor,*r)for r in windows(d[:,2:].reshape(-1,3,3),d[:,1],100,PAMAP2_MAP,d[:,0]))
    return from_rows(rows)


def from_rows(rows):
    return Cohort(np.array([r[0]for r in rows]),np.array([r[1]for r in rows]),np.array([r[2]for r in rows]),np.stack([r[3]for r in rows]),np.stack([r[4]for r in rows]))


def cohort_hash(cohorts):
    h=hashlib.sha256()
    for name in ('mhealth','pamap2'):
        h.update(name.encode())
        c=cohorts[name]
        for k in ('actor','activity','start','current','future'):
            v=np.ascontiguousarray(getattr(c,k),dtype='<i8'if k in ('actor','activity')else'<f8')
            h.update(k.encode());h.update(str(v.shape).encode());h.update(v.tobytes())
    return h.hexdigest()


def write_cohorts(path,cohorts):
    np.savez(path,**{f'{name}_{key}':getattr(c,key)for name,c in cohorts.items()for key in ('actor','activity','start','current','future')})


def read_cohorts(path,digest):
    with np.load(path,allow_pickle=False)as data:
        cs={name:Cohort(*(data[f'{name}_{k}']for k in ('actor','activity','start','current','future')))for name in ('mhealth','pamap2')}
    if cohort_hash(cs)!=digest:raise ValueError("verified descriptor cohort digest")
    return cs


def scale(x,g):
    w=group_weights(g);m=w@x;s=np.maximum(np.sqrt(w@((x-m)**2)),1e-8)
    return m,s


@dataclass(frozen=True)
class RoleAffine:
    mx:np.ndarray
    sx:np.ndarray
    my:np.ndarray
    sy:np.ndarray
    W:np.ndarray
    b:np.ndarray

    def __post_init__(self):
        for k,shape in (('mx',(12,)),('sx',(12,)),('my',(6,)),('sy',(6,)),('W',(12,6)),('b',(6,))):
            a=np.array(getattr(self,k),float,copy=True)
            if a.shape!=shape or not np.isfinite(a).all()or (k in ('sx','sy')and np.any(a<=0)):raise ValueError("positive scales, finite affine role model")
            a.flags.writeable=False;object.__setattr__(self,k,a)

    @property
    def nbytes(self):return sum(getattr(self,k).nbytes for k in ('mx','sx','my','sy','W','b'))

    def predict(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=12 or not np.isfinite(x).all():raise ValueError("only observed current two roles allowed")
        return (((x-self.mx)/self.sx)@self.W+self.b)*self.sy+self.my

    def swap_observed(self):
        ix=np.r_[np.arange(6,12),np.arange(6)]
        return RoleAffine(self.mx[ix],self.sx[ix],self.my,self.sy,self.W[ix],self.b)

    def prior_in(self,mx,sx,my,sy):
        W=(sx/self.sx)[:,None]*self.W*(self.sy/sy)[None,:]
        b=((((mx-self.mx)/self.sx)@self.W+self.b)*self.sy+self.my-my)/sy
        return W,b


def fit_affine(x,y,g,ridge,prior=None):
    x=np.asarray(x,float);y=np.asarray(y,float);g=np.asarray(g)
    if x.shape!=(len(y),12)or y.ndim!=2 or y.shape[1]!=6 or g.shape!=(len(y),)or not np.isfinite(x).all()or not np.isfinite(y).all()or not np.isfinite(ridge)or ridge<=0:raise ValueError("finite role fit")
    mx,sx=scale(x,g);my,sy=scale(y,g);z=(x-mx)/sx;v=(y-my)/sy
    X=np.c_[z,np.ones(len(z))];w=group_weights(g)
    if prior is None:P=np.zeros((13,6))
    else:
        W,b=prior.prior_in(mx,sx,my,sy);P=np.r_[W,b[None,:]]
    A=np.linalg.solve((X*w[:,None]).T@X+ridge*np.eye(13),(X*w[:,None]).T@v+ridge*P)
    return RoleAffine(mx,sx,my,sy,A[:12],A[12])
