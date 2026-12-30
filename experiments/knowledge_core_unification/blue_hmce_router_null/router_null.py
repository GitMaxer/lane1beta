"""Dose-matched geometry with fixed instantaneous router projections.

The frame comes from actual current router weights, not output targets. Nullspace
constraints also retain the rotated motor-preparation router projection. This is
not a guarantee about subsequent recurrent state, spikes, or response.
"""
import math
import numpy as np

ANGLE=.35

def require(v,m):
 if not v:raise ValueError(m)
def frame(router, motor=True):
 a=np.asarray(router,dtype=np.float64)
 require(a.ndim==2 and a.shape[1]==64 and 0<a.shape[0]<=64 and np.isfinite(a).all(),'finite router 64D matrix')
 # R @ roll(q,1) == roll(R,-1,axis=1) @ q.
 f=np.concatenate([a,np.roll(a,-1,axis=1)],axis=0)if motor else a
 _,s,v=np.linalg.svd(f,full_matrices=False)
 tol=max(f.shape)*np.finfo(np.float64).eps*max(float(s[0]),1.)
 basis=v[s>tol];return f,basis

def rotate(q,d,router,*,angle=ANGLE,sham=False,motor=True,seed=360271):
 a=np.asarray(q);r=np.asarray(d,dtype=np.float64)
 require(a.dtype==np.float32 and a.shape==r.shape==(64,)and np.isfinite(a).all()and np.isfinite(r).all()and 0<angle<math.pi/2,'finite FP32 native64 and source direction')
 f,b=frame(router,motor);z=a.astype(np.float64);norm=float(np.linalg.norm(z));require(norm>1e-8,'nonzero native q');z/=norm
 def null(x):return x-b.T@(b@x)
 n=null(z);p=z-n;nr=float(n@n);c=(math.cos(angle)-float(p@p))/nr if nr>1e-14 else -2.
 rec=dict(requested_angle=angle,rank=len(b),null_width=64-len(b),null_energy=nr,sham=sham,motor=motor)
 def abstain(reason):return a.copy(),dict(rec,status=reason,actual_angle=0.,max_router_drift=0.)
 if c < -1+1e-10 or c>1-1e-10 or nr<1e-14:return abstain('infeasible_fixed_angle')
 t=null(r);t-=float(t@n)/nr*n;tn=float(np.linalg.norm(t))
 if tn<1e-8:return abstain('source_tangent_degenerate')
 t/=tn
 if sham:
  rng=np.random.default_rng(seed);s=null(t[rng.permutation(64)]*rng.choice(np.array([-1.,1.]),64));s-=float(s@n)/nr*n;s-=float(s@t)*t;sn=float(np.linalg.norm(s))
  if sn<1e-8:return abstain('sham_tangent_degenerate')
  t=s/sn
 out=(norm*(p+c*n+math.sqrt(max(0.,1-c*c))*math.sqrt(nr)*t)).astype(np.float32)
 od=out.astype(np.float64);nn=float(np.linalg.norm(od));actual=float(math.acos(np.clip(float(od@z)/nn,-1,1)));err=float(np.max(np.abs(f@(od-a.astype(np.float64)))));bound=2e-6*max(1.,norm*float(np.max(np.linalg.norm(f,axis=1))))
 if abs(nn/norm-1)>2e-6 or abs(actual-angle)>2e-6 or err>bound:return abstain('float32_certificate_refused')
 return out,dict(rec,status='qualified',actual_angle=actual,max_router_drift=err,max_allowed_drift=bound,norm_before=norm,norm_after=nn,router_score_before=(f@a.astype(np.float64)).tolist(),router_score_after=(f@od).tolist())
