"""Experimental preprojection contact-conditioned rank-two GOA. No native writes."""
from dataclasses import dataclass
import numpy as np
MODES=('fixed','random','energy','structural','event')
STRESS_MODES=MODES+('event_random','event_energy')
ANGLE=.30; UPDATE=.20
COS,SIN=np.cos(ANGLE),np.sin(ANGLE)

def unit(x):
    n=np.linalg.norm(x)
    if n<=1e-12:raise ValueError('undefined orientation')
    return x/n
@dataclass(frozen=True)
class Receipt:
    owner:str; ordinal:int; lanes:np.ndarray; pair_key:str; branch_gap:np.ndarray; event:np.ndarray

class BranchGOA:
    def __init__(self,projector,native_w,owner,mode,seed=0):
        if mode not in STRESS_MODES:raise ValueError('mode')
        w0=np.asarray(native_w,dtype=float)
        if w0.shape!=(7,64) or not np.isfinite(w0).all() or np.any(w0[~projector.mask]!=0):raise ValueError('actual native contact-owned weights required')
        self.chart=projector;self.owner=owner;self.mode=mode;self.seed=seed
        # Derive exact balanced signed-bin map once from public P_b. Dense P
        # is never retained or evaluated in the per-observation path.
        bins=[];weights=[]
        for b in range(7):
            p=projector.chart(b);i=np.argmax(np.abs(p),axis=0);w=p[i,np.arange(64)]
            if np.any(np.count_nonzero(p,axis=0)!=1) or not np.allclose(p@p.T,np.eye(len(p)),atol=1e-12):raise ValueError('not balanced partial isometry')
            bins.append(i.astype(np.uint8));weights.append(w)
        self.bins=np.stack(bins);self.weights=np.stack(weights);self.u=np.stack([unit(self.weights[b]*np.asarray(native_w[b])[projector.indices[b]][self.bins[b]]) for b in range(7)])
        self.pu=tuple(np.bincount(self.bins[b],weights=self.weights[b]*self.u[b],minlength=len(projector.indices[b])) for b in range(7))
        self.h=np.zeros((7,64));self.theta=np.zeros(7);self.last_ordinal=0;self.epoch=0;self.pairs=0;self.stats=np.zeros((7,64));self.count=np.zeros(7,int);self.changes=np.zeros(7,int);self.seen=set()
    def null(self,b,x):
        i=self.bins[b];w=self.weights[b];z=np.bincount(i,weights=w*x,minlength=len(self.chart.indices[b]));return x-w*z[i]
    def rotate(self,lanes,active=None):
        x=np.asarray(lanes,dtype=float)
        if x.shape!=(7,64) or not np.isfinite(x).all():raise ValueError('finite lanes')
        a=np.ones(7,bool) if active is None else np.asarray(active)
        if a.shape!=(7,) or not np.all((a==0)|(a==1)):raise ValueError('bad active support')
        a=a.astype(bool)
        if np.any(x[~a]!=0):raise ValueError('inactive leakage')
        y=x.copy()
        for b in np.flatnonzero(a & (self.theta!=0)):
            u,h=self.u[b],self.h[b];c,s=COS,SIN;p,q=u@x[b],h@x[b]
            # R is orthogonal on span(u,h). Rotating the input with this sign
            # increases projected sensitivity along h without modifying P or W.
            y[b]+=(c*p+s*q-p)*u+(-s*p+c*q-q)*h
        return y
    def fused_full_budget(self,lanes,active=None):
        """Equivalent P_b R_b x, sparse linear map before any energy/budget.

        Only full contact budget and unity energy; not a replacement for
        ContactProjector.project. P_b h=0 allows null-space content to enter
        the physical projection without forming the rotated 64D vector.
        """
        x=np.asarray(lanes,dtype=float);a=np.ones(7,bool) if active is None else np.asarray(active)
        if a.shape!=(7,) or not np.all((a==0)|(a==1)):raise ValueError('bad active support')
        a=a.astype(bool)
        if x.shape!=(7,64) or a.shape!=(7,) or not np.isfinite(x).all() or np.any(x[~a]!=0):raise ValueError('bad lanes/active')
        out=np.zeros((7,64),dtype=float)
        for b in np.flatnonzero(a):
            i=self.bins[b];w=self.weights[b];n=len(self.chart.indices[b]);z=np.bincount(i,weights=w*x[b],minlength=n)
            if self.theta[b]!=0:
                pu=self.pu[b];z+=((COS-1)*(pu@z)+SIN*(self.h[b]@x[b]))*pu
            out[b,self.chart.indices[b]]=z
        return out.astype(np.float32)
    def observe(self,r):
        if not isinstance(r,Receipt) or r.owner!=self.owner or type(r.ordinal) is not int or r.ordinal<=self.last_ordinal or r.pair_key in self.seen:raise ValueError('foreign/repeated/stale observed pair')
        x=np.asarray(r.lanes,dtype=float);gap=np.asarray(r.branch_gap,dtype=float);event=np.asarray(r.event)
        if x.shape!=(2,7,64) or gap.shape!=(7,) or event.shape!=(7,) or event.dtype!=np.bool_ or not np.isfinite(x).all() or not np.isfinite(gap).all() or np.any(gap<0):raise ValueError('invalid settled observed pair')
        self.last_ordinal=r.ordinal;self.seen.add(r.pair_key);self.pairs+=1
        for b in range(7):
            v=x[:,b];d=v[0]-v[1];m=v.mean(0);u=self.u[b]
            if np.linalg.norm(d)<=1e-8:continue
            self.changes[b]+=1
            if self.mode in ('energy','event_energy'):g=sum(self.null(b,t)*(u@t) for t in v)/2
            else:
                # Structural contrast minus midpoint nuisance. Pair order is
                # unsigned, neither endpoint is assigned a target role by learner.
                g=self.null(b,d)*(u@d)-.25*self.null(b,m)*(u@m)
            if self.mode.startswith('event'):
                if not event[b] or gap[b]<=1e-9:continue
                g*=gap[b]
            if self.mode=='random':continue
            self.stats[b]+=g;self.count[b]+=1
    def _direction(self,b):
        if self.mode=='fixed' or not self.changes[b]:return None
        rng=np.random.default_rng(self.seed+1000*self.epoch+b)
        if self.mode=='random' or (self.mode=='event_random' and self.count[b]):g=self.null(b,rng.normal(size=64))
        elif self.count[b] and np.linalg.norm(self.stats[b])>1e-12:g=self.null(b,self.stats[b])
        else:return None
        if np.linalg.norm(g)<=1e-12:return None
        h=unit(g)
        if self.theta[b]==0:return h
        tangent=h-self.h[b]*(self.h[b]@h)
        if np.linalg.norm(tangent)<=1e-12:return None
        return unit(np.cos(UPDATE)*self.h[b]+np.sin(UPDATE)*unit(tangent))
    def eligible_rotations(self):return np.array([self._direction(b) is not None for b in range(7)],bool)
    def settle_epoch(self,allowed=None):
        if self.pairs==0:raise ValueError('no causal observations')
        allow=np.ones(7,bool) if allowed is None else np.asarray(allowed,bool)
        if allow.shape!=(7,):raise ValueError('bad matched update mask')
        for b in np.flatnonzero(allow):
            h=self._direction(b)
            if h is None:continue
            self.h[b]=h;self.theta[b]=ANGLE
        self.epoch+=1;self.stats.fill(0);self.count.fill(0);self.changes.fill(0);self.pairs=0
    @property
    def bytes(self):return self.u.nbytes+self.h.nbytes+self.theta.nbytes+self.stats.nbytes+self.count.nbytes+self.changes.nbytes+self.bins.nbytes+self.weights.nbytes+sum(v.nbytes for v in self.pu)
