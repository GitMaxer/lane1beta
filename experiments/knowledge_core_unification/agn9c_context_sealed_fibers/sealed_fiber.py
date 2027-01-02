"""Antecedent-open, context-sealed rotations on a native conductance sphere.

This research operator changes neither native weights nor source geometry.
No realized stochastic word is an input to the live receptor.
"""
from dataclasses import dataclass
import numpy as np
from receptor import Receiver, orthogonal_chart, role_feature
from geometry import ROLE, ANGLE_LADDER

TURNS=(.45,.30,.15)
EPS=1e-10

class Fiber:
    """V={x: support(x) subset free, x perpendicular to 1,u,c};
    rotate only the projection v of d into V, leaving its complement exact.
    """
    def __init__(self,d,u,c,free):
        self.d=np.asarray(d,float)
        self.free=np.asarray(free,bool).copy()
        n=len(self.d)
        if self.free.shape!=(n,) or np.shape(u)!=(n,) or np.shape(c)!=(n,):
            raise ValueError("fiber shapes")
        if not np.isfinite(np.r_[d,u,c]).all():raise ValueError("finite chart")
        self.ids=np.flatnonzero(self.free)
        A=np.stack([np.ones(n),u,c],axis=1)[self.ids]
        if len(self.ids):
            U,s,_=np.linalg.svd(A,full_matrices=False)
            self.U=U[:,s>EPS*max(s[0],1.)]
        else:self.U=np.empty((0,0))
        self.v=self.project(self.d)
        self.radius=float(np.linalg.norm(self.v))
        self.active=self.radius>EPS and len(self.ids)>self.U.shape[1]+1
        self.axis=self.v/self.radius if self.active else np.zeros(n)

    def project(self,x):
        x=np.asarray(x,float)
        if x.shape!=self.d.shape:raise ValueError("fiber vector")
        a=x[self.ids];out=np.zeros_like(self.d)
        out[self.ids]=a-self.U@(self.U.T@a)
        return out

    def tangent(self,x):
        a=self.project(x)
        return a-self.axis*float(a@self.axis) if self.active else np.zeros_like(a)

    def steer(self,x):
        a=self.tangent(x);r=np.linalg.norm(a)
        return a/r if r>EPS else None

    def rotate(self,w,chord):
        if not self.active or w is None or not 0<=chord<=2*self.radius:
            raise ValueError("infeasible fiber rotation")
        if abs(np.linalg.norm(w)-1)>1e-8 or np.linalg.norm(self.tangent(w)-w)>1e-8:
            raise ValueError("non-tangent steering")
        phi=2*np.arcsin(chord/(2*self.radius))
        return self.d+(np.cos(phi)-1)*self.v+np.sin(phi)*self.radius*w

    def bounds(self):
        """Necessary (not joint-sufficient) coordinate reach for all small turns.
        Monotone envelope adds separate maxima; no fake joint reachable vector.
        """
        if not self.active:return np.zeros_like(self.d),np.zeros_like(self.d)
        diag=np.zeros_like(self.d)
        diag[self.ids]=1-np.sum(self.U**2,axis=1)
        diag=np.maximum(diag-self.axis**2,0.)
        rad=self.radius*np.sin(TURNS[0])*np.sqrt(diag)
        shift=(np.cos(TURNS[0])-1)*self.v
        return np.minimum(shift,0)-rad,np.maximum(shift,0)+rad

@dataclass(frozen=True)
class FiberMap:
    receiver:Receiver
    sealed:np.ndarray
    mode:str="learned"
    def __post_init__(self):
        a=np.array(self.sealed,bool,copy=True)
        if a.shape!=(self.receiver.n,) or self.mode not in ("learned","shuffled","static","unlocked"):
            raise ValueError("sealed map")
        a.flags.writeable=False
        object.__setattr__(self,"sealed",a)
    @property
    def n(self):return self.receiver.n
    @property
    def rank(self):return self.receiver.rank
    def respond(self,f):return self.receiver.respond(f)

def pack(g,alpha,branch,ff,contacts,weights,maps,opened):
    g=np.asarray(g,float);n=len(g);opened=np.asarray(opened,bool)
    alpha,branch,ff,contacts,weights=(np.asarray(x,float) for x in (alpha,branch,ff,contacts,weights))
    if (g.shape!=(n,) or opened.shape!=(n,) or alpha.shape!=(n,7)
        or branch.shape!=(7,) or ff.shape!=(n,64) or contacts.shape!=(7,64)
        or weights.shape!=(n,) or np.any((g<0)|(g>8)) or np.any((weights<0)|(weights>1))
        or not all(np.isfinite(x).all() for x in (g,alpha,branch,ff,contacts,weights))):
        raise ValueError("physical conductance/open ABI")
    f=role_feature(branch,contacts)
    u,rho,d,Q=orthogonal_chart(g,alpha,branch,ff,contacts,weights)
    diag=dict(feature=f,basis=Q,base_direction=d,radius=float(rho),angle=0.,
              residual_norm={},fiber=dict(active=False,reason="chart",chord=0.,
              free=0,locked_error=0.,context_error=0.,chord_error=0.,changed_locked=0))
    original={k:g.astype(np.float32) for k in maps}
    if (set(maps)!={"base","learned","shuffled","static","unlocked"}
        or maps["base"].rank!=0 or any(m.n!=n for m in maps.values())
        or any(m.mode!=k for k,m in maps.items() if k!="base")
        or any(not np.array_equal(m.sealed,maps["learned"].sealed) for k,m in maps.items() if k!="base")):
        raise ValueError("matched comparison cohort")
    if rho<EPS or np.linalg.norm(d)<EPS:return original,0.,{},diag
    # A degenerate chart cannot certify an independent context axis.
    fibers={};steer={};reason="chart"
    if Q.shape[1]==3 and maps["learned"].rank:
        c=Q[:,2];reason="support_or_steering"
        for k,m in maps.items():
            if k=="base":continue
            if m.n!=n:raise ValueError("zone size")
            free=opened & (~m.sealed if m.mode!="unlocked" else True)
            b=Fiber(d,u,c,free)
            raw=(alpha[:,list(ROLE)]@branch[list(ROLE)] if m.mode=="static" else m.respond(f))*weights
            fibers[k]=b;steer[k]=b.steer(raw)
        if all(v.active and steer[k] is not None for k,v in fibers.items()):
            # Same correction chord, hence same physical norm at any native angle.
            for turn in TURNS:
                chord=min(2*b.radius*np.sin(turn/2) for b in fibers.values())
                dirs={"base":d,**{k:b.rotate(steer[k],chord) for k,b in fibers.items()}}
                for angle in ANGLE_LADDER:
                    y=_physical(g,u,rho,angle,dirs)
                    if y is None:continue
                    locked=max(np.max(np.abs(dirs[k][~b.free]-d[~b.free]),initial=0.) for k,b in fibers.items())
                    ctx=max(abs(float(c@(v-d))) for v in dirs.values())
                    err=max(abs(np.linalg.norm(v-d)-chord) for k,v in dirs.items() if k!="base")
                    changed=sum(int(np.count_nonzero(y[k][~b.free]!=y["base"][~b.free])) for k,b in fibers.items())
                    if max(locked,ctx,err)>1e-8 or changed:
                        raise RuntimeError("context fiber invariant")
                    diag.update(angle=angle,directions=dirs,residual_norm={k:float(np.linalg.norm(v-d)) for k,v in dirs.items()},
                        fiber=dict(active=True,reason="active",chord=float(chord),
                        free=int(fibers["learned"].free.sum()),locked_error=float(locked),
                        context_error=float(ctx),chord_error=float(err),changed_locked=changed))
                    return y,angle,_dose(y,g),diag
            reason="bounds"
    # Common abstention; preserve the unmodified stock dual receptor.
    diag["fiber"]["reason"]=reason if maps["learned"].rank else "zero_rank"
    for angle in ANGLE_LADDER:
        ys=_physical(g,u,rho,angle,{k:d for k in maps})
        if ys is not None:
            diag.update(angle=angle,directions={k:d for k in maps})
            return ys,angle,_dose(ys,g),diag
    return original,0.,{},diag

def _dose(ys,g):
    return {k:float(np.linalg.norm(y.astype(float)-g)) for k,y in ys.items()}

def _physical(g,u,rho,angle,dirs):
    yy={k:g.mean()+rho*(np.cos(angle)*u+np.sin(angle)*v) for k,v in dirs.items()}
    if any(np.any((v<0)|(v>8)) for v in yy.values()):return None
    ys={k:y.astype(np.float32) for k,y in yy.items()}
    for y in ys.values():
        x=y.astype(float)
        if not np.isclose(x.sum(),g.sum(),rtol=2e-7,atol=2e-6) or not np.isclose(x@x,g@g,rtol=2e-7,atol=2e-6):
            raise RuntimeError("native conductance conservation")
    return ys
