"""Bounded order-sensitive level-2 local path geometry.

For declared coordinate planes, preserve antisymmetric iterated integral
(area) and total displacement. Chen concatenation is exact up to numerical
rounding; path order is not discarded. No full quadratic/Clifford algebra,
no assertion of invertibility or global metric. Units are explicit coordinate
units and HKB clock ticks, not implicitly seconds.
"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class PathSignature:
    start:tuple[float,...]
    end:tuple[float,...]
    displacement:tuple[float,...]
    planes:tuple[tuple[int,int],...]
    area:tuple[float,...]
    length:float
    start_time:int
    end_time:int

    @property
    def duration(self):return self.end_time-self.start_time

    @property
    def numeric_nbytes(self):return 8*(len(self.start)+len(self.end)+len(self.displacement)+len(self.area)+2*len(self.planes)+3)

    def then(self,other):
        if type(other)is not PathSignature or self.planes!=other.planes or self.end!=other.start or self.end_time!=other.start_time:raise ValueError('explicit contiguous path segment required')
        a=np.array(self.displacement);b=np.array(other.displacement);d=a+b
        cross=np.array([.5*(a[i]*b[j]-a[j]*b[i])for i,j in self.planes]);area=np.array(self.area)+np.array(other.area)+cross
        if not np.isfinite(d).all()or not np.isfinite(area).all()or not np.isfinite(self.length+other.length):raise ValueError('nonfinite composed trajectory')
        return PathSignature(self.start,other.end,tuple(map(float,d)),self.planes,tuple(map(float,area)),self.length+other.length,self.start_time,other.end_time)


def summarize(points,times,planes):
    p=np.asarray(points,dtype=np.float64);ts=tuple(times);pl=tuple(tuple(v)for v in planes)
    if p.ndim!=2 or not 2<=len(p)<=8192 or not 1<=p.shape[1]<=512 or not np.isfinite(p).all():raise ValueError('bounded finite path required')
    if len(ts)!=len(p) or any(type(t)is not int or t<0 or t>=1<<53 for t in ts) or any(y<=x for x,y in zip(ts,ts[1:])):raise ValueError('strictly ordered observed clock required')
    if len(pl)>128 or len(set(pl))!=len(pl) or any(len(k)!=2 or any(type(i)is not int for i in k) or not 0<=k[0]<k[1]<p.shape[1] for k in pl):raise ValueError('bounded declared oriented planes required')
    d=np.diff(p,axis=0);prefix=p[:-1]-p[0];delta=p[-1]-p[0]
    area=tuple(float(.5*np.sum(prefix[:,i]*d[:,j]-prefix[:,j]*d[:,i]))for i,j in pl)
    length=float(np.sum(np.linalg.norm(d,axis=1)))
    if not np.isfinite(delta).all()or not np.isfinite(area).all()or not np.isfinite(length):raise ValueError('nonfinite trajectory summary')
    return PathSignature(tuple(map(float,p[0])),tuple(map(float,p[-1])),tuple(map(float,delta)),pl,area,length,ts[0],ts[-1])
