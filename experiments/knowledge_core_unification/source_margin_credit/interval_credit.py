"""Bounded detached all-vocab local credit geometry. No writes or execution authority.

Caller must independently authenticate actual current owner/read/source authority;
these functions solve on supplied finite observed floats, not a public native
teacher API. FP32 represented direction verified in FP64 ideal rank-one law.
"""
from __future__ import annotations
import math
import numpy as np
DIM_CAP=1024; ROW_CAP=128; VOCAB_CAP=50257; SWEEPS=128; TOL=2e-7; COMP_CAP=1.5

def require(ok,msg):
 if not ok:raise ValueError(msg)

def valid_array(x,dtype,ndim):return type(x)is np.ndarray and x.dtype==dtype and x.ndim==ndim and x.flags.c_contiguous and np.isfinite(x).all()

def positive_floors(S,T,anchor):
 require(valid_array(S,np.dtype('float32'),2) and type(T)is np.ndarray and T.dtype==np.int64 and T.shape==(len(S),) and valid_array(anchor,np.dtype('float64'),1) and anchor.shape==(len(S),) and (anchor>0).all() and (T>=0).all() and (T<S.shape[1]).all(),'current source-positive floor geometry')
 m=[]
 for s,t in zip(S,T):
  v=s.astype(np.float64);gap=float(v[t]-max(v[:t].max(initial=-np.inf),v[t+1:].max(initial=-np.inf)));m.append(gap)
 m=np.asarray(m,np.float64);ok=m>0.;f=np.where(ok,np.maximum(.9*m,np.minimum(m,.5*anchor)),0.)
 return m,f,ok

def prepare(X,S,T,anchor,x,e,gain):
 require(valid_array(X,np.dtype('float32'),2) and 1<=len(X)<=ROW_CAP and 1<=X.shape[1]<=DIM_CAP and valid_array(S,np.dtype('float32'),2) and S.shape[0]==len(X) and 2<=S.shape[1]<=VOCAB_CAP,'bounded old score/read inventory')
 require(valid_array(x,np.dtype('float32'),1) and x.shape==(X.shape[1],) and valid_array(e,np.dtype('float32'),1) and e.shape==(S.shape[1],),'bounded current read/error geometry')
 require(type(gain) in (float,int) and math.isfinite(gain) and 0<gain<=.25 and 1e-8<=np.linalg.norm(x.astype(np.float64))<=128. and np.linalg.norm(e.astype(np.float64))<=1.415 and np.max(np.abs(e))<=1.000001,'bounded local teacher dose')
 require(np.max(np.abs(S))<=1e6 and np.all((np.linalg.norm(X.astype(np.float64),axis=1)>1e-8)&(np.linalg.norm(X.astype(np.float64),axis=1)<=128.)),'bounded native score/read values')
 m,f,ok=positive_floors(S,T,anchor);return m,f,ok

def intervals(X,S,T,e,gain,floor,ok):
 # Collapse all competitors into exact per-source signed bounds, one lower/upper.
 X64=X[ok].astype(np.float64);lo=[];hi=[];rivals=[]
 for s,t,f in zip(S[ok],T[ok],floor[ok]):
  v=s.astype(np.float64);gap=v[t]-v;d=gain*(float(e[t])-e.astype(np.float64));b=f-gap;d[t]=0.;b[t]=0.
  require(np.max(b)<=1e-12,'positive margin origin must be feasible')
  lower=np.full(len(v),-np.inf);upper=np.full(len(v),np.inf);p=d>0;n=d<0
  lower[p]=b[p]/d[p];upper[n]=b[n]/d[n];L=float(lower.max());U=float(upper.min())
  require(L<=0<=U and L<=U,'empty margin interval')
  lo.append(L);hi.append(U);rivals.append((int(lower.argmax()) if math.isfinite(L) else None,int(upper.argmin()) if math.isfinite(U) else None))
 if not len(X64):return np.empty((0,X.shape[1])),np.empty(0),np.empty(0),rivals
 norms=np.linalg.norm(X64,axis=1);return X64/norms[:,None],np.array(lo)/norms,np.array(hi)/norms,rivals

def violations(A,l,u,y):
 if not len(A):return 0.
 z=A@y.astype(np.float64);return max(0.,float(np.max(l-z)),float(np.max(z-u)))

def radial(A,l,u,x):
 if not len(A):return 1.
 v=A@x;mask=(v>u)&(v>0);neg=(v<l)&(v<0)
 cap=min(1.,float(np.min(u[mask]/v[mask])) if mask.any() else math.inf,float(np.min(l[neg]/v[neg])) if neg.any() else math.inf)
 return max(0.,cap)

def span_basis(A,rtol=1e-12):
 if not len(A):return np.empty((A.shape[1],0),np.float64)
 _,s,v=np.linalg.svd(A,full_matrices=False);return v[:int((s>max(1e-13,s[0]*rtol)).sum())].T.copy()

def project_closest(A,l,u,x):
 # Deterministic Dykstra with scalar correction per slab. The ball contains
 # zero and exact projection cannot amplify norm; explicit final check still.
 z=x.copy();q=np.zeros(len(A),np.float64);converged=False
 if violations(A,l,u,z)==0:return z,dict(sweeps=0,fallback=False,converged=True)
 for i in range(SWEEPS):
  prev=z.copy()
  for j,a in enumerate(A):
   v=z+q[j]*a;dot=float(a@v);clipped=min(u[j],max(l[j],dot));q[j]=dot-clipped;z=v-q[j]*a
  if np.linalg.norm(z-prev)<=1e-10 and violations(A,l,u,z)<=1e-10:converged=True;break
 if not converged or np.linalg.norm(z)>np.linalg.norm(x)+1e-9 or violations(A,l,u,z)>1e-9:
  # The bounded solve may abstain from directional benefit; same-origin scalar safe.
  return x*radial(A,l,u,x),dict(sweeps=i+1,fallback=True,converged=False)
 return z,dict(sweeps=i+1,fallback=False,converged=True)

def represent(A,l,u,x,y):
 # Enforce no amplification and actual float32 represented direction.
 xnorm=float(np.linalg.norm(x));n=float(np.linalg.norm(y));require(np.isfinite(y).all(),'nonfinite projected direction')
 if n>xnorm:y=y*(xnorm/n)
 z=np.asarray(y,dtype=np.float32);status='represented'
 if violations(A,l,u,z)>TOL or np.linalg.norm(z.astype(np.float64))>xnorm*(1+1e-7):
  z=np.asarray(x*(.999999*radial(A,l,u,x)),dtype=np.float32);status='radial_fallback'
 if violations(A,l,u,z)>TOL or np.linalg.norm(z.astype(np.float64))>xnorm*(1+1e-7):
  z=np.zeros_like(z);status='zero_safe_refusal'
 require(violations(A,l,u,z)<=TOL and np.linalg.norm(z.astype(np.float64))<=xnorm*(1+1e-7),'represented direction not safe')
 return z,status

def null_compensate(A,l,u,Q,x,z):
 p=Q@(Q.T@z);r=z-p;rnorm=float(np.linalg.norm(r));radius=float(np.linalg.norm(x));rem=radius*radius-float(p@p)
 if rnorm<=1e-12 or rem<=0:return z,1.
 beta=max(1.,min(COMP_CAP,math.sqrt(rem)/rnorm));y=p+beta*r
 return y,beta

def score_slack(X,S,T,e,gain,y,floor,ok):
 if not ok.any():return math.inf
 v=X[ok].astype(np.float64)@y.astype(np.float64);worst=math.inf;ee=e.astype(np.float64)
 for r,t,f,z in zip(S[ok],T[ok],floor[ok],v):
  rr=r.astype(np.float64);d=rr[t]-rr+gain*z*(ee[t]-ee)-f;d[t]=np.inf;worst=min(worst,float(d.min()))
 return worst

def certify_ideal(X,S,T,e,gain,floor,ok,A,l,u,x,y):
 # Interval tolerance is geometric; enforce separately the actual ideal score
 # margin tolerance before returning any intended safe represented direction.
 z,status=represent(A,l,u,x,y)
 if score_slack(X,S,T,e,gain,z,floor,ok)<-TOL:
  z,status=represent(A,l,u,x,x*(.999999*radial(A,l,u,x)));status='score_radial_fallback'
 if score_slack(X,S,T,e,gain,z,floor,ok)<-TOL:z=np.zeros_like(z);status='zero_safe_refusal'
 require(score_slack(X,S,T,e,gain,z,floor,ok)>=-TOL,'ideal full-vocabulary margin floor not safe')
 return z,status

def direction_set(X,S,T,anchor,x,e,gain,history):
 require(valid_array(history,np.dtype('float32'),2) and 1<=len(history)<=ROW_CAP and history.shape[1]==X.shape[1] and np.max(np.linalg.norm(history.astype(np.float64),axis=1))<=128.,'bounded historical reference basis')
 m,f,ok=prepare(X,S,T,anchor,x,e,gain);A,l,u,rivals=intervals(X,S,T,e,gain,f,ok);Q=span_basis(A);Qh=span_basis(history.astype(np.float64),rtol=1e-6);xx=x.astype(np.float64);xn=float(np.linalg.norm(xx))
 ph=Qh@(Qh.T@xx);rh=xx-ph;p=Q@(Q.T@xx);r=xx-p;alpha=radial(A,l,u,xx)
 z,receipt=project_closest(A,l,u,xx);comp,beta=null_compensate(A,l,u,Q,xx,z)
 # Matched decision floor for all scalar controls. Blue uniform slack policy
 # attenuates the parallel component by one scalar, then compensates ALL y.
 # Pure Blue's cap may exceed one; derive unrestricted bound for p, not radial clamp.
 vp=A@p;pos=vp>0;neg=vp<0;cap=min(float(np.min(u[pos]/vp[pos])) if pos.any() else math.inf,float(np.min(l[neg]/vp[neg])) if neg.any() else math.inf)
 blue=r+min(1.,max(0.,.98*cap))*p
 uniform=r+min(1.,max(0.,.98*cap/COMP_CAP))*p;un=float(np.linalg.norm(uniform));uniform*=min(COMP_CAP,xn/max(un,1e-300))
 candidate,rep=certify_ideal(X,S,T,e,gain,f,ok,A,l,u,xx,z);recovered,rep2=certify_ideal(X,S,T,e,gain,f,ok,A,l,u,xx,comp)
 controls={'stock':xx,'historic_projection':rh,'historic_norm_sham':xx*(np.linalg.norm(rh)/xn),'current_projection':r,'radial_margin':xx*alpha,'uniform_parallel_slack':blue,'uniform_slack_compensated':uniform,'slab_closest':candidate,'slab_null_compensated':recovered,'slab_norm_sham':xx*(np.linalg.norm(recovered.astype(np.float64))/xn)}
 out={k:np.asarray(v,np.float32)for k,v in controls.items()}
 # Apply same representation safety to intended protected controls, not stock/shams.
 for k in ('current_projection','radial_margin','uniform_parallel_slack','uniform_slack_compensated'):
  out[k],_=certify_ideal(X,S,T,e,gain,f,ok,A,l,u,xx,out[k].astype(np.float64))
 return out,dict(current_positive=int(ok.sum()),old_rank=Q.shape[1],historical_rank=Qh.shape[1],floors=f,old_margins=m,positive=ok,lower=l,upper=u,rival_extrema=rivals,raw_margin_alpha=alpha,uniform_parallel_alpha=min(1.,max(0.,.98*cap)),null_compensation=beta,solver=receipt,representation=rep,comp_representation=rep2)

def measure(X,S,T,x,e,gain,y,floor,ok,new_scores,new_target):
 X64=X.astype(np.float64);yy=y.astype(np.float64);xx=x.astype(np.float64);ee=e.astype(np.float64);s=S[ok].astype(np.float64)+gain*(X64[ok]@yy)[:,None]*ee[None,:];tt=T[ok];m=[]
 for q,t in zip(s,tt):m.append(float(q[t]-max(q[:t].max(initial=-np.inf),q[t+1:].max(initial=-np.inf))))
 m=np.asarray(m,np.float64);slack=m-floor[ok];rival=int(np.argmax(np.where(np.arange(len(new_scores))==new_target,-np.inf,new_scores)))
 alignment=float(xx@yy/(xx@xx));norm=float(np.linalg.norm(yy)/np.linalg.norm(xx));new_delta=float(gain*(xx@yy)*(ee[new_target]-ee[rival]))
 return dict(alignment=alignment,norm_ratio=norm,new_margin_gain=new_delta,old_positive_remaining=int((m>0).sum()),floor_violations=int((slack< -TOL).sum()),min_floor_slack=float(slack.min()) if len(slack) else None)
