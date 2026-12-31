"""FIT-only typed orthogonal phase geometry learned from actual physical reads.

No token IDs/labels used in eigensystem (the source split uses observed prompt
membership; native phase is physical metadata). Complementary rank-half
projectors maximize retained observed phase energy in each typed block. A
frozen learned projection can later be applied to both native read and its
transpose credit; current module is detached and never installed. Independent
CAL physical reads test retention; no language efficacy claim.
"""
import numpy as np
from .projection import BLOCKS,typed_mask

def require(ok,msg):
 if not ok:raise ValueError(msg)

def learn(onset,stop,blocks=BLOCKS):
 a=np.asarray(onset,float);b=np.asarray(stop,float);require(a.ndim==2 and b.ndim==2 and a.shape[1]==b.shape[1]==sum(blocks) and min(len(a),len(b))>=2 and np.isfinite(a).all()and np.isfinite(b).all(),'finite actual phase cohorts')
 projectors=[];offset=0
 for d in blocks:
  x=a[:,offset:offset+d];y=b[:,offset:offset+d];offset+=d;D=x.T@x/len(x)-y.T@y/len(y);v,U=np.linalg.eigh(D);Q=U[:,-d//2:];P=Q@Q.T
  require(np.max(abs(P-P.T))<1e-10 and np.max(abs(P@P-P))<1e-10 and abs(np.trace(P)-d/2)<1e-9,'orthogonal complementary rank')
  projectors.append(P)
 return tuple(projectors)

def apply(x,projectors,onset):
 x=np.asarray(x,float);require(type(onset)is bool and x.shape[-1]==sum(len(p)for p in projectors),'valid phase projection');offset=0;z=[]
 for p in projectors:
  d=len(p);v=x[...,offset:offset+d];offset+=d;z.append(v@p if onset else v-v@p)
 return np.concatenate(z,axis=-1)

def random_projectors(seed,blocks=BLOCKS,haar=False):
 if not haar:
  mask=typed_mask(seed,blocks);o=0;ps=[]
  for d in blocks:ps.append(np.diag(mask[o:o+d].astype(float)));o+=d
  return tuple(ps)
 rng=np.random.default_rng(seed);ps=[]
 for d in blocks:
  u=np.linalg.qr(rng.normal(size=(d,d//2)))[0];ps.append(u@u.T)
 return tuple(ps)

def metrics(onset,stop,projectors):
    a=np.asarray(onset,float);b=np.asarray(stop,float);u=apply(a,projectors,True);v=apply(b,projectors,False)
    ratio=lambda x,y:float(np.sum(y*y)/max(np.sum(x*x),1e-20))
    def separation(x,y):
        n=len(x);I,J=np.triu_indices(n,1);before=np.linalg.norm(x[I]-x[J],axis=1);after=np.linalg.norm(y[I]-y[J],axis=1);nz=before>1e-10
        return float(np.median(after[nz]/before[nz]))if nz.any()else None
    return dict(onset_energy=ratio(a,u),stop_energy=ratio(b,v),joint_energy=float((np.sum(u*u)+np.sum(v*v))/(np.sum(a*a)+np.sum(b*b))),onset_distance_ratio=separation(a,u),stop_distance_ratio=separation(b,v),cross_phase_max=float(np.max(abs(u@v.T))))
