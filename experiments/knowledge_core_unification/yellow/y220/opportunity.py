"""Detached opportunity maximization. No native writes, authority, or defaults."""
import numpy as np
from scipy.optimize import minimize
from direction import intervals, margins
from prewrite import envelope
from shortcut_prewrite import propose as reference

def optimize(S,Q,y,x,e,g,eligible,wn,*,teacher="direct",f=.01,tol=3e-5):
    """Select an independently certifiable candidate or keep Y219.

    teacher='direct' is primary; 'scalar' is an explicit teacher tradeoff
    diagnostic, not dominance over Y219. Input rows must already be authorized.
    """
    if teacher not in ("direct","scalar"):
        raise ValueError("unknown teacher floor")
    S=np.asarray(S,np.float64); Q=np.asarray(Q,np.float64)
    y=np.asarray(y,np.int64); x=np.asarray(x); e=np.asarray(e)
    eligible=np.asarray(eligible)
    z0,base=reference(S,Q,y,x,e,g,eligible,wn,f,tol)
    R=float(np.linalg.norm(x.astype(np.float64)))
    xd=x.astype(np.float64); ed=e.astype(np.float64)
    b,bl,bh=envelope(S,Q,y,e,g,z0,wn)
    m=margins(S,y); native=margins(S+g*np.outer(Q@xd,ed),y)
    target=np.minimum(f,native)
    ids=np.flatnonzero((m<=0)&(native>m+1e-5)&(target>b+1e-5))
    cap=target[ids]-b[ids]
    dot_floor=base["teacher_dot"] if teacher=="direct" else base["scalar_dot"]
    record=dict(teacher=teacher,reference=base["mode"],opportunity_rows=ids.tolist(),
                baseline_deficit=float(cap.sum()),candidate_deficit=float(cap.sum()),
                teacher_dot=base["teacher_dot"],direct_dot=base["teacher_dot"],
                scalar_dot=base["scalar_dot"],accepted=False,iterations=0,
                reason="no opportunity",execution_permitted=False)
    if not len(ids):
        return z0,record
    # Pure real-coordinate constraints; numerical admission below uses full
    # represented envelope, not optimizer status or its active subset.
    floor=np.minimum(m,f)
    lower=np.where(eligible,np.maximum(floor,b-2e-7),b-2e-7)
    lower=np.minimum(lower,b)  # incumbent may have tiny certified floor slack
    try:
        lo,hi=intervals(S,y,ed,g,lower,np.ones(len(y),bool))
    except ValueError:
        record["reason"]="empty source slab"; return z0,record
    # Include the observed teacher and reference direction in the span.
    _,sing,Vh=np.linalg.svd(np.vstack((Q,xd,z0.astype(np.float64))),full_matrices=False)
    U=Vh[sing>1e-11].T; C=Q@U; c=U.T@xd; w0=U.T@z0.astype(np.float64)
    if np.max(np.abs(Q-C@U.T))>1e-9 or np.linalg.norm(xd-U@c)>1e-9:
        record["reason"]="incomplete span"; return z0,record
    k=len(c); p=len(ids); start=np.r_[w0,np.zeros(p)]
    A=[]; a=[]
    def add(row,rhs):
        A.append(row); a.append(float(rhs))
    for i in range(len(y)):
        r=np.r_[C[i],np.zeros(p)]
        if np.isfinite(hi[i]): add(r,hi[i])
        if np.isfinite(lo[i]): add(-r,-lo[i])
    add(np.r_[-c,np.zeros(p)],-(dot_floor-1e-7))
    slopes=g*(ed[y,None]-ed[None,:]); intercept=S[np.arange(len(y)),y,None]-S
    def worst(z):
        v=intercept[ids]+slopes[ids]*(Q[ids]@z)[:,None]
        v[np.arange(p),y[ids]]=np.inf
        rival=v.argmin(1)
        return rival,v[np.arange(p),rival]
    seen=set()
    def cut(j,rival):
        if (j,int(rival)) in seen: return False
        seen.add((j,int(rival))); i=ids[j]
        row=np.r_[-slopes[i,rival]*C[i],np.zeros(p)]; row[k+j]=1.
        add(row,intercept[i,rival]-b[i]); return True
    rivals,_=worst(z0.astype(np.float64))
    for j,rival in enumerate(rivals): cut(j,rival)
    grad=np.r_[np.zeros(k),-np.ones(p)]
    def objective(v): return float(grad@v)
    def norm_con(v): return R*R-float(v[:k]@v[:k])
    def norm_jac(v): return np.r_[-2*v[:k],np.zeros(p)]
    q=None
    for step in range(8):
        M=np.asarray(A); h=np.asarray(a)
        result=minimize(objective,start,jac=lambda v:grad,method="SLSQP",
                        bounds=[(None,None)]*k+[(0,float(t)) for t in cap],
                        constraints=[dict(type="ineq",fun=norm_con,jac=norm_jac),
                                     dict(type="ineq",fun=lambda v:h-M@v,jac=lambda v:-M)],
                        options=dict(ftol=1e-10,maxiter=240))
        z=U@result.x[:k]; new_rivals,actual=worst(z)
        missing=result.x[k:]-(actual-b[ids])
        record["iterations"]=step+1
        if not np.all(np.isfinite(result.x)):
            record["reason"]="nonfinite solution"; return z0,record
        if np.max(missing)<=1e-7 and np.all(M@result.x<=h+1e-7):
            q=z.astype(np.float32); break
        changed=False
        for j,rival in enumerate(new_rivals):
            if missing[j]>1e-7: changed=cut(j,rival) or changed
        if not changed: break
        start=result.x
    record["cuts"]=len(seen)
    if q is None:
        record["reason"]="cutting plane incomplete"; return z0,record
    cm,cl,ch=envelope(S,Q,y,e,g,q,wn)
    dot=float(xd@q.astype(np.float64)); deficit=float(np.maximum(0,target[ids]-cm[ids]).sum())
    record.update(proposed_deficit=deficit,proposed_teacher_dot=dot)
    safe=(np.linalg.norm(q.astype(np.float64))<=R+1e-7
          and dot>=dot_floor-1e-6 and np.all(cl>=bh-tol)
          and np.all(cl[eligible]>=floor[eligible]-tol)
          and np.all(cl[eligible]>0)
          and not np.any((b>0)&(cl<=0)))
    if not safe:
        record["reason"]="represented full-rival numeric refusal"; return z0,record
    if deficit>=record["baseline_deficit"]-1e-5:
        record["reason"]="no material opportunity improvement"; return z0,record
    record.update(accepted=True,reason="certified opportunity improvement",
                  candidate_deficit=deficit,teacher_dot=dot,
                  margins=cm.tolist(),lower=cl.tolist(),upper=ch.tolist())
    return q,record
