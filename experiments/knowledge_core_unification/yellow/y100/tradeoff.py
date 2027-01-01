"""Current-read preserving relaxed all-rival local trust candidates.

Only detached training score geometry; no inference authority,
no live write, no guaranteed global optimum.
"""
import numpy as np
from slab import intervals
from align import choose as strict_choose
from dual_trust import choose as trust

def choose(x,q,Q,S,y,e,g,floor):
    x,q,Q,S,e=map(lambda a:np.asarray(a,np.float64),(x,q,Q,S,e))
    y=np.asarray(y,dtype=np.int64)
    R=float(np.linalg.norm(x));nq=float(np.linalg.norm(q))
    if not 1e-4<=floor<=.05 or x.ndim!=1 or q.shape!=x.shape or R<=1e-10 or nq<=1e-10:
        raise ValueError("fixed current native source vectors")
    l,h,_,_=intervals(S,y,e,g,.05)
    z,_,_=strict_choose(x,q,Q,l,h)
    threshold=float(q@z);base_teacher=float(x@z)
    lo,hi,_,_=intervals(S,y,e,g,floor)
    best=z.copy();gain=base_teacher;selected="strict";records=[]
    # Relaxed set contains strict baseline. Try fixed teacher/read
    # Pareto mixtures, then convex interpolation back to that baseline
    # when only the current read dot requires repair.
    for mix in (0.,.125,.25,.375,.5,.625,.75,.875,1.):
        p=(1-mix)*x/R+mix*q/nq;n=float(np.linalg.norm(p))
        if n<=1e-12:continue
        p*=R/n;v,m=trust(p,Q,lo,hi);d=float(q@v);a=float(x@v)
        # When v misses read threshold it cannot be repaired by mixing
        # only with z (on the boundary). Keep it for pairing with
        # surplus-read candidates; never permit silent read loss.
        records.append(dict(mix=mix,v=v,read_dot=d,teacher_dot=a,solver=m))
    candidates=[("strict",z)]+[(str(r["mix"]),r["v"])for r in records]
    # Every pair can be intersected with the required read halfspace.
    # Convex combination feasible for relaxed slabs and norm ball.
    for i,(name,a) in enumerate(candidates):
        for other,b in candidates[i+1:]:
            da,db=float(q@a)-threshold,float(q@b)-threshold
            if (da<0<db)or(db<0<da):
                t=-da/(db-da);v=(1-t)*a+t*b
                candidates_name=f"{name}:{other}"
                value=float(x@v);dots=Q@v
                if value>gain+1e-12 and float(q@v)>=threshold-1e-10 and np.all(dots>=lo-1e-8)and np.all(dots<=hi+1e-8)and np.linalg.norm(v)<=R+1e-8:
                    best=v.copy();gain=value;selected=candidates_name
    for name,v in candidates:
        value=float(x@v);dots=Q@v
        if value>gain+1e-12 and float(q@v)>=threshold-1e-10 and np.all(dots>=lo-1e-8)and np.all(dots<=hi+1e-8)and np.linalg.norm(v)<=R+1e-8:
            best=v.copy();gain=value;selected=name
    assert float(q@best)>=threshold-1e-10 and gain>=base_teacher-1e-12
    return best,z,dict(floor=floor,strict_read_dot=threshold,strict_teacher_dot=base_teacher,chosen_read_dot=float(q@best),chosen_teacher_dot=gain,selected=selected,candidates=[{k:v for k,v in r.items()if k!="v"}for r in records],execution_permitted=False)
