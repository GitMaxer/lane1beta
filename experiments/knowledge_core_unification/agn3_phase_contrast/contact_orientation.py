"""Bounded support-preserving contact orientation and same-angle sham.
Uses only the local physical W and source vector. No semantic labels or outcomes.
This changes the geometry, not the native weight, threshold, or source dose.
"""
from dataclasses import replace
import numpy as np

ANGLE=.35

def orient(x,w,rng,*,angle=ANGLE,sham=False):
    x=np.asarray(x,dtype=np.float64);w=np.asarray(w,dtype=np.float64)
    if x.shape!=w.shape or x.ndim!=2 or not np.isfinite(x).all() or not np.isfinite(w).all() or not (0<=angle<=np.pi/4):raise ValueError('finite same-shape local chart, bounded angle')
    out=x.copy(); used=[]
    for i in range(len(x)):
        idx=np.flatnonzero(x[i]);
        if len(idx)<3:continue
        a=x[i,idx];b=w[i,idx]; norm=np.linalg.norm(a);bn=np.linalg.norm(b)
        if norm<1e-12 or bn<1e-12:continue
        u=a/norm;v=b/bn;cos=float(np.clip(u@v,-1.,1.));
        if abs(cos)<1e-12 or abs(cos)>1-1e-10:continue
        target=np.sign(cos)*v; tangent=target-(u@target)*u;tangent/=np.linalg.norm(tangent)
        theta=min(angle,np.arccos(abs(cos)))
        # Sham lies in the same tangent plane but perpendicular to the actual
        # W-gradient. Both use identical angle, support, branch norm and sign.
        z=rng.normal(size=len(idx));z-=u*(u@z);z-=tangent*(tangent@z);zn=np.linalg.norm(z)
        if zn<1e-10:continue
        d=z/zn if sham else tangent
        y=norm*(np.cos(theta)*u+np.sin(theta)*d)
        if not np.all(np.abs(y)>np.finfo(np.float32).tiny):continue
        out[i,idx]=y;used.append((i,float(theta)))
    return out.astype(np.float32),tuple(used)

class OrientedChart:
    def __init__(self, base,w,seed,sham=False):
        self.base=base;self.w=np.asarray(w,dtype=np.float64).copy();self.seed=int(seed);self.sham=bool(sham)
    def project(self,*args,**kw):
        f=self.base.project(*args,**kw)
        if kw.get('mode','balanced')!='balanced':return f
        x=f.branch_values;y,used=orient(x,self.w,np.random.default_rng(self.seed),sham=self.sham)
        if not np.array_equal(y!=0,x!=0):raise RuntimeError('contact support changed')
        if not np.allclose(np.linalg.norm(y.astype(np.float64),axis=1),np.linalg.norm(x.astype(np.float64),axis=1),rtol=1e-7,atol=1e-9):raise RuntimeError('branch norm changed')
        return replace(f,values=y.sum(axis=0),branch_values=y,delivered_squared_norm=float(np.sum(y.astype(np.float64)**2)),multiply_adds=f.multiply_adds+sum(20*np.count_nonzero(x[i])+8 for i,_ in used))
