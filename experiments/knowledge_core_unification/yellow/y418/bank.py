"""Exact bounded count histograms for source-excluded physical calibration.
Detached compiled cache, source revision/owner checks, no live write authorization.
"""
from __future__ import annotations
import hashlib,numpy as np
N=16;MAX_COUNT=128;MAX_TOTAL=N*MAX_COUNT

def _rows(x):
    a=np.asarray(x)
    if a.ndim!=3 or a.shape[1:]!=(8,2) or not len(a) or a.dtype.kind not in 'iu' or np.any(a<0) or np.any(a>MAX_COUNT):raise ValueError('typed physical schedules')
    return np.array(a,dtype=np.uint8,order="C",copy=True)
def _hist(a):
    r=a.reshape(-1,N);h=np.zeros((N,MAX_COUNT+1),dtype=np.int64)
    np.add.at(h,(np.tile(np.arange(N),len(r)),r.ravel()),1)
    t=np.bincount(r.sum(1,dtype=np.int64),minlength=MAX_TOTAL+1).astype(np.int64)
    return h,t

def project(m,lo,hi,total):
    v=np.array(m,dtype=int,copy=True);base=v.copy();lo=np.asarray(lo);hi=np.asarray(hi)
    while int(v.sum())!=total:
        positive=int(v.sum())<total;ids=np.flatnonzero(v<hi) if positive else np.flatnonzero(v>lo)
        if not len(ids):raise ValueError('infeasible source budget')
        costs=2*(v[ids]-base[ids])+1 if positive else -2*(v[ids]-base[ids])+1
        i=ids[np.lexsort((ids,costs))[0]];v[i]+=1 if positive else -1
    return v.reshape(8,2)

class Bank:
    def __init__(self,owner):
        if type(owner) is not str or not owner:raise ValueError('owner')
        self.owner=owner;self._groups={};self._latest={};self.generation=0;self._h=np.zeros((N,MAX_COUNT+1),dtype=np.int64);self._t=np.zeros(MAX_TOTAL+1,dtype=np.int64)
    def _check(self,owner,generation):
        if owner!=self.owner or type(generation) is not int or generation!=self.generation:raise ValueError('stale or foreign owner')
    def put(self,source,revision,schedules,*,owner,generation):
        self._check(owner,generation)
        if type(source) is not str or not source or type(revision) is not int or revision<0:raise ValueError('source/revision')
        a=_rows(schedules);old=self._groups.get(source)
        if source in self._latest and revision<=self._latest[source]:raise ValueError('stale source revision')
        h,t=_hist(a);nh=self._h.copy();nt=self._t.copy()
        if old is not None:
            oh,ot=_hist(old[1]);nh-=oh;nt-=ot
        nh+=h;nt+=t
        if np.any(nh<0) or np.any(nt<0):raise ValueError('histogram underflow')
        a.setflags(write=False);self._groups[source]=(revision,a);self._latest[source]=revision;self._h=nh;self._t=nt;self.generation+=1
        return self.generation
    def revoke(self,source,revision,*,owner,generation):
        self._check(owner,generation);old=self._groups.get(source)
        if type(source) is not str or not source or type(revision) is not int or revision<0 or old is None or old[0]!=revision:raise ValueError('source revision mismatch')
        h,t=_hist(old[1]);nh=self._h-h;nt=self._t-t
        if np.any(nh<0) or np.any(nt<0):raise ValueError('histogram underflow')
        del self._groups[source];self._h=nh;self._t=nt;self.generation+=1
        return self.generation
    def envelope(self,source,*,owner,generation):
        self._check(owner,generation);old=self._groups.get(source)
        if old is None:raise ValueError('unqualified source')
        h,t=_hist(old[1]);h=self._h-h;t=self._t-t;n=int(t.sum())
        if n<1 or np.any(h<0) or np.any(t<0) or not np.all(h.sum(1)==n):raise ValueError('empty or invalid fit inventory')
        lo=np.argmax(h>0,axis=1);hi=MAX_COUNT-np.argmax(h[:,::-1]>0,axis=1)
        m=np.argmax(np.cumsum(h,axis=1)>(n-1)//2,axis=1);total=int(np.argmax(t>0))
        return (m,lo,hi,total),dict(owner=self.owner,generation=self.generation,excluded_source=source,source_revision=old[0],fit_rows=n,min_total=total,excluded_sha256=hashlib.sha256(old[1].tobytes()).hexdigest())
    def exclude(self,source,*,owner,generation):
        data,receipt=self.envelope(source,owner=owner,generation=generation)
        return project(*data),receipt
