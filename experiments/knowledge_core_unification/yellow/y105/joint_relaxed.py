"""Research-only bounded STOP credit with two observed constraint families."""
import numpy as np
from slab import intervals,project
from dual_trust import choose as trust
def choose(x,z,Q,S,y,e,g,A,b,floor):
    x,z,Q,S,e,A,b=map(lambda a:np.asarray(a,np.float64),(x,z,Q,S,e,A,b))
    y=np.asarray(y,dtype=np.int64)
    R=float(np.linalg.norm(z));rx=float(np.linalg.norm(x))
    if (x.ndim!=1 or z.shape!=x.shape or A.ndim!=2 or A.shape!=(len(b),len(x))
        or Q.shape!=(len(y),len(x)) or not all(np.isfinite(v).all()for v in (x,z,Q,S,e,A,b))
        or not 1e-4<=floor<=.05 or rx<=1e-10 or R>rx+2e-6 or np.any(b>1e-8)):
        raise ValueError("actual represented STOP and previous teacher constraints")
    lo,hi,m,f=intervals(S,y,e,g,floor)
    X=np.concatenate((Q,A),axis=0);l=np.concatenate((lo,np.minimum(b,0.)));h=np.concatenate((hi,np.full(len(A),np.inf)))
    if R<=1e-12:return z.copy(),z.copy(),dict(radius=R,zero=True,execution_permitted=False)
    p=x*(R/rx)
    slab,_,sm=project(p,X,l,h);v,tm=trust(p,X,l,h)
    # Numerical trust result need not improve exact projection if stopped
    # early; keep better verified feasible teacher-dot.
    if float(x@slab)>float(x@v)+1e-12:v=slab.copy()
    for u in (slab,v):
        dot=X@u
        assert np.all(dot>=l-1e-8)and np.all(dot<=h+1e-8)and np.linalg.norm(u)<=R+1e-8
    return v,slab,dict(floor=floor,radius=R,old_native_norm=rx,original_teacher_dot=float(x@z),candidate_teacher_dot=float(x@v),slab_teacher_dot=float(x@slab),source_positive=int((m>0).sum()),historical_constraints=len(A),slab_math=sm,trust_math=tm,zero=False,execution_permitted=False)
