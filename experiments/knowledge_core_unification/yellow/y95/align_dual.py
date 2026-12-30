"""Research-only same-source read/teacher credit alignment."""
import numpy as np
from dual_trust import choose as certified
def choose(x,q,X,lo,hi,*,self_ratio=.9):
 x=np.asarray(x,np.float64);q=np.asarray(q,np.float64);X=np.asarray(X,np.float64)
 R=float(np.linalg.norm(x));nq=float(np.linalg.norm(q))
 if x.shape!=q.shape or x.ndim!=1 or not np.isfinite(x).all()or not np.isfinite(q).all()or R<=1e-10 or nq<=1e-10 or not .9<=self_ratio<=1.:raise ValueError("actual complete source vectors")
 base,bmeta=certified(x,X,lo,hi);base_x=float(x@base);base_q=float(q@base);best=base.copy();key=(base_q,base_x,0.);records=[]
 for mix in (.25,.5,.75,1.):
  p=(1-mix)*x/R+mix*q/nq;n=float(np.linalg.norm(p))
  if n<=1e-12:continue
  p*=R/n;z,m=certified(p,X,lo,hi);dot_x=float(x@z);dot_q=float(q@z);v=X@z
  eligible=bool(dot_x>=self_ratio*base_x-1e-10 and np.linalg.norm(z)<=R+1e-8 and np.all(v>=lo-1e-8)and np.all(v<=hi+1e-8))
  records.append(dict(mix=mix,dot_x=dot_x,dot_q=dot_q,eligible=eligible,trust_search=m))
  k=(dot_q,dot_x,-mix)
  if eligible and k>key:best=z.copy();key=k
 final=X@best
 assert np.all(final>=lo-1e-8)and np.all(final<=hi+1e-8)and float(x@best)>=self_ratio*base_x-1e-10 and float(q@best)>=base_q-1e-10 and np.linalg.norm(best)<=R+1e-8
 return best,base,dict(base_teacher_dot=base_x,base_read_dot=base_q,chosen_teacher_dot=float(x@best),chosen_read_dot=float(q@best),chosen_mix=-key[2],self_ratio=self_ratio,base_certificate=bmeta,candidates=records,execution_permitted=False)
