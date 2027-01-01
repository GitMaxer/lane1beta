"""Sparse dual-coordinate replay for qualified recurrent FIT margin rows.
No runtime write. Full-vocabulary certification remains mandatory.
"""
from dataclasses import dataclass
import numpy as np
import time

@dataclass
class Result:
    status:str; reason:str; columns:tuple=(); candidate:np.ndarray|None=None
    norm:float=0.; lower:float=0.; margin:float=0.; sweeps:int=0; updates:int=0
    constraints:int=0; audits:int=0; seconds:float=0.; gap:float=0.

def solve(W,X,y,*,cap,qualified,margin=.02,guard=2e-6,max_sweeps=4000,order='forward',seed=0,audit_mode='dense',tol=2e-8,relative_gap=1e-5):
    start=time.perf_counter(); W=np.asarray(W);X=np.asarray(X,dtype='f8');raw_y=np.asarray(y)
    if raw_y.ndim!=1 or raw_y.dtype.kind not in ('i','u') or type(qualified) is not bool:raise ValueError('exact integer targets and explicit qualification required')
    y=raw_y.astype('i8')
    if W.dtype not in (np.float32,np.float64) or not np.isfinite(margin) or margin<=0 or not np.isfinite(guard) or guard<0 or type(max_sweeps) is not int or max_sweeps<1 or not np.isfinite(tol) or tol<=0 or not np.isfinite(relative_gap) or relative_gap<=0:raise ValueError('invalid numerical controls')
    def out(status,reason,**kw):return Result(status,reason,seconds=time.perf_counter()-start,**kw)
    if not qualified:return out('refused','missing_qualified_current_observations')
    if W.ndim!=2 or X.ndim!=2 or X.shape[1]!=W.shape[0] or len(X)!=len(y) or len(X)==0 or not np.isfinite(X).all() or not np.isfinite(W).all() or not np.isfinite(cap) or cap<0 or np.any(y<0) or np.any(y>=W.shape[1]):raise ValueError('bad inputs')
    K=X@X.T;diag=2*K.diagonal();n,v=len(X),W.shape[1]
    if np.any(diag<=1e-20):return out('refused','absent_or_degenerate_observation')
    b=np.concatenate([X@W[:,j:j+4096].astype('f8') for j in range(0,v,4096)],axis=1);scores=b.copy();
    # Dual F=rhs·l−.5||D||². Sparse coefficient map D_col=X.T @ a_col.
    a={}; lamb={}; rhs={}; updates=audits=0; target=margin+guard; rng=np.random.default_rng(seed)
    if audit_mode not in ('dense','cached'):raise ValueError('audit_mode')
    inactive_ids=np.full(n,-1,dtype='i8');inactive_best=np.full(n,-np.inf);inactive_valid=set()
    def refresh_inactive():
        # Outside a.keys() no column score ever changes. Recompute the exact
        # static envelope only if the active set grows; ties use smallest ID.
        nonlocal inactive_valid
        if set(a)==inactive_valid and np.all(inactive_ids>=0):return
        inactive_valid=set(a)
        for i in range(n):
            row=b[i].copy();row[y[i]]=-np.inf
            if inactive_valid:row[list(inactive_valid)]=-np.inf
            j=int(np.argmax(row));inactive_ids[i]=j;inactive_best[i]=row[j]
    def active_norm2():return sum(float(q@K@q) for q in a.values())
    def worst():
        nonlocal audits
        audits+=1; own=scores[np.arange(n),y].copy()
        if audit_mode=='cached':
            refresh_inactive();comp=inactive_ids.copy();other=inactive_best.copy()
            for j in sorted(a):
                better=(y!=j)&((scores[:,j]>other)|((scores[:,j]==other)&(j<comp)));comp[better]=j;other[better]=scores[better,j]
        else:
            scores[np.arange(n),y]=-np.inf;comp=np.argmax(scores,axis=1);other=scores[np.arange(n),comp].copy();scores[np.arange(n),y]=own
        return comp,own-other
    def visit(k):
        nonlocal updates
        i,j=k;t=int(y[i]);old=lamb[k];new=max(0.,old+(target-scores[i,t]+scores[i,j])/diag[i]);d=new-old
        if d==0:return
        lamb[k]=new;a.setdefault(t,np.zeros(n));a.setdefault(j,np.zeros(n));a[t][i]+=d;a[j][i]-=d;scores[:,t]+=d*K[:,i];scores[:,j]-=d*K[:,i];updates+=1
    last_dual=0.
    for sweep in range(1,max_sweeps+1):
        comp,mm=worst();
        for i,j in enumerate(comp):
            k=(i,int(j))
            if mm[i]<target-tol and k not in lamb:lamb[k]=0.;rhs[k]=target-b[i,y[i]]+b[i,j]
        ks=list(lamb)
        if order=='reverse':ks.reverse()
        elif order=='shuffled':rng.shuffle(ks)
        elif order!='forward':raise ValueError('unknown order')
        for k in ks:visit(k)
        norm2=active_norm2();dual=sum(lamb[k]*rhs[k] for k in lamb)-.5*norm2;last_dual=max(0.,dual);lower=np.sqrt(2*last_dual);nn=np.sqrt(max(0.,norm2));gap=max(0.,.5*norm2-dual);comp,mm=worst()
        if lower>cap+1e-8:return out('refused','guarded_dual_lower_exceeds_cap',lower=lower,norm=nn,sweeps=sweep,updates=updates,constraints=len(lamb),audits=audits,gap=gap)
        if min(mm)>=target-tol and gap<=max(1e-10,relative_gap*.5*norm2):
            cols=tuple(sorted(a));candidate=np.stack([(W[:,c].astype('f8')+X.T@a[c]).astype(W.dtype) for c in cols],axis=1) if cols else np.empty((len(W),0),dtype=W.dtype)
            represented=np.stack([candidate[:,j].astype('f8')-W[:,c].astype('f8') for j,c in enumerate(cols)],axis=1) if cols else candidate.astype('f8');actual=float(np.linalg.norm(represented)); sc=b.copy()
            if cols:sc[:,cols]=X@candidate.astype('f8')
            own=sc[np.arange(n),y].copy();sc[np.arange(n),y]=-np.inf;actual_margin=float(np.min(own-sc.max(1)))
            if actual>cap+1e-8 or actual_margin<margin:return out('refused','represented_candidate_failed',norm=actual,lower=lower,margin=actual_margin,sweeps=sweep,updates=updates,constraints=len(lamb),audits=audits,gap=gap)
            return out('fit_only_candidate','global_margin_audit_required_native',columns=cols,candidate=candidate,norm=actual,lower=float(lower),margin=actual_margin,sweeps=sweep,updates=updates,constraints=len(lamb),audits=audits,gap=gap)
    return out('refused','iteration_limit_not_infeasibility',norm=nn,lower=float(lower),margin=float(min(mm)),sweeps=sweep,updates=updates,constraints=len(lamb),audits=audits,gap=gap)
