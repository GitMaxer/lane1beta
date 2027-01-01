"""Research-only residual STOP progress, represented local rank-one geometry."""
import numpy as np
def req(v,m):
 if not v:raise ValueError(m)
def margin(S,y):
 a=S.copy();q=np.arange(len(y));target=a[q,y].copy();a[q,y]=-np.inf
 return target-a.max(1)
def feasible_cap(S,B,y,f,limit=.75):
 i=np.arange(len(y));gap=S[i,y][:,None]-S;sl=B[i,y][:,None]-B;active=np.isfinite(f)[:,None]&(sl<0);active[i,y]=False
 if not np.any(active):return limit
 safe=gap-f[:,None];req(float(safe[active].min())>=-1e-10,"base quarter must be feasible")
 return min(limit,max(0.,float(np.min(np.maximum(safe[active],0.)/(-sl[active])))-1e-12))
def candidate(S,Q,y,z,x,teacher,err,gain,own=None,n_onset=36):
 S=np.asarray(S,np.float64);Q=np.asarray(Q,np.float64);y=np.asarray(y,dtype=np.int64);z=np.asarray(z,np.float64);x=np.asarray(x,np.float64);teacher=np.asarray(teacher,np.float64).reshape(-1,len(z));err=np.asarray(err,np.float64)
 req(S.shape==(len(Q),len(err))and Q.shape[1]==len(z)==len(x)and n_onset<=len(Q)and n_onset>0 and np.isfinite(S).all()and np.isfinite(Q).all()and np.isfinite(z).all()and np.isfinite(x).all()and np.isfinite(teacher).all()and np.isfinite(err).all() and gain>0,"finite actual STOP problem")
 H=np.vstack((Q[:n_onset],teacher));_,s,V=np.linalg.svd(H,full_matrices=False);rank=int((s>1e-10*max(1.,s[0])).sum());B=V[:rank];r=z-B.T@(B@z)
 hmax=float(np.max(np.abs(H@r)));req(hmax<1e-8,"exact represented protected read orthogonality")
 q0=.25*z;S0=S+gain*np.outer(Q@q0,err);m0=margin(S0,y);D=gain*np.outer(Q@r,err)
 floors=np.full(len(y),-np.inf);stop=np.arange(len(y))>=n_onset;eligible=stop&(m0>0);floors[eligible]=np.minimum(.05,m0[eligible])
 if own is not None:
  req(n_onset<=own<len(y),"own conditional STOP row");floors[own]=m0[own]
 progress=float(x@r);a=feasible_cap(S0,D,y,floors)if progress>1e-10 else 0.
 q=q0+a*r;req(np.linalg.norm(q)<=np.linalg.norm(z)+1e-8,"bounded original direction norm")
 M=margin(S+gain*np.outer(Q@q,err),y);req(np.max(np.abs(M[:n_onset]-m0[:n_onset]))<1e-9 and np.all(M[np.isfinite(floors)]>=floors[np.isfinite(floors)]-1e-9),"represented quarter content unchanged and STOP protected")
 q32=q.astype(np.float32).astype(np.float64);M32=margin(S+gain*np.outer(Q@q32,err),y)
 return dict(alpha=a,rank=rank,residual_norm=float(np.linalg.norm(r)),original_norm=float(np.linalg.norm(z)),teacher_add_progress=a*progress,teacher_quarter=float(x@q0),teacher_full=float(x@z),candidate_norm=float(np.linalg.norm(q)),max_orthogonal_residual=hmax,max_ONSET_margin_error=float(np.max(np.abs(M[:n_onset]-m0[:n_onset]))),max_ONSET_margin_error_fp32=float(np.max(np.abs(M32[:n_onset]-m0[:n_onset]))),new_STOP_floor_losses=int(((M<floor_copy(floors)-1e-8)&np.isfinite(floors)).sum()),own_STOP_add_gain=float(M[own]-m0[own])if own is not None else None,own_STOP_quarter_gain=float(m0[own]-margin(S,y)[own])if own is not None else None,own_STOP_full_gain=float(margin(S+gain*np.outer(Q@z,err),y)[own]-margin(S,y)[own])if own is not None else None,candidate_stop_positive=int((M[n_onset:]>0).sum()),quarter_stop_positive=int((m0[n_onset:]>0).sum()),q=q)
def floor_copy(f):return f
