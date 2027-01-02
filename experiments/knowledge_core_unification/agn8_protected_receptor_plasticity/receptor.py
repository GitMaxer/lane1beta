"""Small versioned local synaptic receptor blocks.
No alteration of the source hypervector, native W, or any decoder. The
readout state is an actual opt-in physical receptor, not a classifier.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib,json
import numpy as np
from geometry import ROLE,CONTEXT,centered,unit,view,tangent,ANGLE_LADDER,CONTEXT_AMPLITUDE

DIM=67
MAX_RANK=4
MAX_RESIDUAL=.55
VERSION="agn8-receptor-rank-v1"

def role_feature(branch,contacts):
    branch=np.asarray(branch,float);contacts=np.asarray(contacts,float)
    if branch.shape!=(7,) or contacts.shape!=(7,64) or not np.isfinite(np.concatenate([branch,contacts.ravel()])).all():
        raise ValueError("actual delivered role chart required")
    # Role scalar interactions and occupied contact coordinates remain
    # separate components; context complement is still read by base dual.
    b=unit(branch[list(ROLE)]);c=unit(contacts[list(ROLE)].sum(0))
    return np.concatenate([b,c])/np.sqrt(2.)

@dataclass(frozen=True)
class Receiver:
    left:np.ndarray
    right:np.ndarray
    def __post_init__(self):
        a=np.array(self.left,dtype=float,copy=True);b=np.array(self.right,dtype=float,copy=True)
        if a.ndim!=2 or b.shape!=(DIM,a.shape[1]) or a.shape[0]<2 or a.shape[1]>MAX_RANK or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("bounded receiver rank")
        if np.linalg.norm(a@b.T)>2.0+1e-10:raise ValueError("receiver trust bound")
        a.flags.writeable=False;b.flags.writeable=False
        object.__setattr__(self,"left",a);object.__setattr__(self,"right",b)
    @classmethod
    def zero(cls,n):return cls(np.empty((n,0)),np.empty((DIM,0)))
    @property
    def n(self):return self.left.shape[0]
    @property
    def rank(self):return self.left.shape[1]
    @property
    def nbytes(self):return self.left.nbytes+self.right.nbytes
    @property
    def norm(self):return float(np.linalg.norm(self.left@self.right.T))
    def respond(self,f):
        f=np.asarray(f,float)
        if f.shape!=(DIM,) or not np.isfinite(f).all() or np.linalg.norm(f)>1.+1e-9:raise ValueError("normalized local role feature")
        return self.left@(self.right.T@f)
    def append(self,delta,scale=1.):
        if not isinstance(delta,Receiver) or delta.n!=self.n or not 0<=scale<=1:raise ValueError("bounded receiver transaction")
        if scale==0 or delta.rank==0:return self
        return Receiver(np.concatenate([self.left,delta.left*scale],axis=1),
                        np.concatenate([self.right,delta.right],axis=1))
    def scaled(self,s):
        if not 0<=s<=1:raise ValueError("bounded scaling")
        return Receiver(self.left*s,self.right) if s else Receiver.zero(self.n)
    def state(self):
        return dict(version=VERSION,n=self.n,rank=self.rank,left=self.left.tolist(),right=self.right.tolist())
    @classmethod
    def from_state(cls,d):
        if not isinstance(d,dict) or set(d)!={"version","n","rank","left","right"} or d["version"]!=VERSION or type(d["n"]) is not int or type(d["rank"]) is not int or not 0<=d["rank"]<=MAX_RANK or d["n"]<2:
            raise ValueError("receiver state schema")
        a=np.asarray(d["left"],float);b=np.asarray(d["right"],float)
        if a.shape!=(d["n"],d["rank"]) or b.shape!=(DIM,d["rank"]):raise ValueError("receiver state shape")
        return cls(a,b)
    def digest(self):
        return hashlib.sha256(json.dumps(self.state(),sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def orthogonal_chart(g,alpha,branch,ff,contacts,weights):
    g=np.asarray(g,float);x=centered(g);radius=np.linalg.norm(x);u=unit(x);z=np.zeros(7)
    r=tangent(view(alpha,branch,ff,contacts,z,ROLE)*weights,u)
    c=tangent(view(alpha,branch,ff,contacts,z,CONTEXT)*weights,u)
    if np.linalg.norm(r)>1e-12:
        c=unit(c-r*(r@c))
        d=(np.sqrt(1.-CONTEXT_AMPLITUDE**2)*r+CONTEXT_AMPLITUDE*c
           if np.linalg.norm(c)>1e-12 else r)
    else:d=c
    cols=[v for v in (u,r,c) if np.linalg.norm(v)>1e-12]
    Q=np.stack(cols,axis=1) if cols else np.empty((len(g),0))
    return u,radius,unit(d),Q

def normal_residual(v,basis):
    x=centered(v);Q=np.asarray(basis,float)
    return x-Q@(Q.T@x)

def receiver_pack(g,alpha,branch,ff,contacts,weights,maps):
    """Fixed dual role/context plane plus a bounded learned perpendicular
    neural receptor. Role/context ratio stays fixed; geometry and total
    native conductance remain invariant. Same angle for declared controls.
    """
    g=np.asarray(g,float);n=len(g)
    alpha=np.asarray(alpha,float);branch=np.asarray(branch,float);ff=np.asarray(ff,float)
    contacts=np.asarray(contacts,float);weights=np.asarray(weights,float)
    if g.shape!=(n,) or alpha.shape!=(n,7) or branch.shape!=(7,) or ff.shape!=(n,64) or contacts.shape!=(7,64) or weights.shape!=(n,) or np.any((g<0)|(g>8)) or np.any((weights<0)|(weights>1)) or not all(np.isfinite(v).all() for v in (g,alpha,branch,ff,contacts,weights)):
        raise ValueError("native receptive ABI")
    f=role_feature(branch,contacts)
    u,rho,d,Q=orthogonal_chart(g,alpha,branch,ff,contacts,weights)
    base={k:g.astype(np.float32) for k in maps}
    diag=dict(feature=f,basis=Q,base_direction=d,radius=float(rho),angle=0.)
    if rho<1e-10 or np.linalg.norm(d)<1e-10:return base,0.,{},diag
    dirs={};residual_norm={}
    for k,m in maps.items():
        if m.n!=n:raise ValueError("receiver zone shape")
        r=normal_residual(m.respond(f),Q)
        nr=np.linalg.norm(r);r*=min(1.,MAX_RESIDUAL/max(nr,1e-30))
        dirs[k]=unit(d+r);residual_norm[k]=float(np.linalg.norm(r))
    for angle in ANGLE_LADDER:
        ys={k:g.mean()+rho*(np.cos(angle)*u+np.sin(angle)*v) for k,v in dirs.items()}
        if any(np.any((v<0)|(v>8)) for v in ys.values()):continue
        ys={k:v.astype(np.float32) for k,v in ys.items()}
        for v in ys.values():
            if not np.isclose(v.astype(float).sum(),g.sum(),rtol=2e-7,atol=2e-6) or not np.isclose(np.sum(v.astype(float)**2),np.sum(g**2),rtol=2e-7,atol=2e-6):
                raise RuntimeError("native conductor conservation")
        diag.update(angle=angle,residual_norm=residual_norm,directions=dirs)
        return ys,angle,{k:float(np.linalg.norm(v.astype(float)-g)) for k,v in ys.items()},diag
    return base,0.,{},diag
