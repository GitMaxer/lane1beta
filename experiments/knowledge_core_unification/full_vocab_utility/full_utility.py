"""Prospective full-vocabulary source-rehearsal forecast (detached, no writes).

Exact frozen linear score arithmetic, not promised native next-step learning.
Caller must independently qualify current source/feature/projector provenance.
Never treats historical or held scores as a current full baseline.
"""
from dataclasses import dataclass
import hashlib,json
import numpy as np


def require(c,m):
    if not c:raise ValueError(m)

def _next(x):return np.nextafter(x,np.inf)

def _margin(S,y):
    q=S.copy();correct=q[np.arange(len(y)),y].copy();q[np.arange(len(y)),y]=-np.inf
    return correct-q.max(axis=1)

def _fast_margin(S,y):
    """Exact rival max without copying dense score matrix. Reference stays separate."""
    correct=S[np.arange(len(y)),y].copy();rivals=S.max(axis=1)
    for i in np.flatnonzero(rivals==correct):
        k=y[i];left=S[i,:k].max(initial=-np.inf);right=S[i,k+1:].max(initial=-np.inf);rivals[i]=max(left,right)
    return correct-rivals

def utility(m,start,penalty):
    floor=np.clip(start,0.,.05)
    return float(-np.logaddexp(0.,-m).sum()-penalty*np.maximum(floor-m,0.)[start>0].sum())

def _shape_pin(a):
    h=hashlib.sha256();h.update(json.dumps([str(a.dtype),a.shape],separators=(',',':')).encode());h.update(memoryview(np.ascontiguousarray(a)).cast('B'));return h.hexdigest()

@dataclass(frozen=True)
class Input:
    sources:tuple[str,...]
    token_ids:tuple[int,...]
    y:np.ndarray             # actual ONSET target COLUMN (integer index, not guessed)
    baseline:np.ndarray      # current full scores X @ W; MUST be supplied, never inferred
    coefficients:np.ndarray  # [candidate source, phase 2, probe], raw X @ z (NOT premultiplied gain)
    gains:np.ndarray         # [candidate source, phase 2] exact nonnegative historical gain
    errors:np.ndarray        # [candidate source, phase 2, V], historical full-vocab CE errors
    phase_targets:np.ndarray # [candidate source, phase 2], exact historical target columns
    contexts:tuple[int,...]
    known_cols:tuple[int,...] # all actual history phase target columns + EOS, not authority
    baseline_kind:str       # caller-declared evidence scope: never authenticated here
    source_receipt_shas:tuple[str,...]
    projector_sha:str


def eligible(x,byte_cap):
    require(type(x)is Input and type(byte_cap)is int and 1<=byte_cap<=268435456,'bounded exact interface')
    require(type(x.baseline)is np.ndarray and x.baseline.ndim==2 and x.baseline.dtype==np.float64 and x.baseline.flags.c_contiguous,'explicit full current FP64 baseline required')
    n,v=x.baseline.shape
    require(0<n<=128 and 1<v<=65536 and type(x.sources)is tuple and len(x.sources)==n==len(set(x.sources)) and all(type(s)is str and 0<len(s)<=256 for s in x.sources),'bounded unique witnessed source inventory')
    require(type(x.token_ids)is tuple and len(x.token_ids)==v==len(set(x.token_ids)) and all(type(t)is int and t>=0 for t in x.token_ids),'exact vocabulary column inventory')
    require(type(x.y)is np.ndarray and x.y.dtype==np.int64 and x.y.shape==(n,) and x.y.flags.c_contiguous and np.all((0<=x.y)&(x.y<v)),'actual native target columns')
    require(type(x.coefficients)is np.ndarray and x.coefficients.shape==(n,2,n) and x.coefficients.dtype==np.float64 and x.coefficients.flags.c_contiguous,'two actual historical phases')
    require(type(x.gains)is np.ndarray and x.gains.shape==(n,2) and x.gains.dtype==np.float64 and x.gains.flags.c_contiguous and np.all((0<=x.gains)&(x.gains<=1e6)),'exact bounded historical local gains')
    require(type(x.errors)is np.ndarray and x.errors.shape==(n,2,v) and x.errors.dtype==np.float64 and x.errors.flags.c_contiguous,'explicit historical FULL vocabulary CE errors required')
    require(type(x.phase_targets)is np.ndarray and x.phase_targets.dtype==np.int64 and x.phase_targets.flags.c_contiguous and x.phase_targets.shape==(n,2) and np.all((0<=x.phase_targets)&(x.phase_targets<v)) and np.array_equal(x.phase_targets[:,0],x.y),'actual native phase target columns')
    require(type(x.contexts)is tuple and len(x.contexts)==n and all(type(c)is int for c in x.contexts),'witnessed context inventory')
    require(type(x.known_cols)is tuple and 2<=len(x.known_cols)<=128 and len(x.known_cols)==len(set(x.known_cols)) and all(type(c)is int and 0<=c<v for c in x.known_cols) and set(map(int,x.phase_targets.flat))<=set(x.known_cols),'actual known target shortlist')
    def sh(s):return type(s)is str and len(s)==64 and all(c in '0123456789abcdef'for c in s)
    require(type(x.source_receipt_shas)is tuple and len(x.source_receipt_shas)==n and all(sh(s)for s in x.source_receipt_shas) and sh(x.projector_sha),'explicit caller provenance hashes')
    require(x.baseline_kind in ('current_full_training_claim','synthetic_completion','synthetic_oracle'),'declared baseline scope')
    # Conservative logical allocation accounting: inputs, mutable/current S,
    # full candidate delta, candidate score temporary, margins copy and work.
    estimated=x.errors.nbytes+x.coefficients.nbytes+x.gains.nbytes+x.y.nbytes+x.phase_targets.nbytes+6*x.baseline.nbytes
    require(estimated<=byte_cap,'bounded forecast allocation')
    require(all(np.isfinite(a).all()for a in (x.baseline,x.coefficients,x.gains,x.errors)),'finite source forecast arrays')
    # Exact donor CE errors are bounded [-1,1]; no sparse approximation allowed.
    require(np.max(np.abs(x.errors))<=1.0000001 and np.max(np.abs(x.coefficients))<=1e6 and np.max(np.abs(x.baseline))<=1e12,'bounded finite forecast values')
    # Actual CE: one nonnegative target, other columns nonpositive, near-zero sum
    # (FP32 softmax and subtraction rounding allowed). Caller supplies phase target proof.
    for j in range(n):
        for p in (0,1):
            e=x.errors[j,p];t=x.phase_targets[j,p]
            require(e[t]>=0 and not np.any(e[:t]>0) and not np.any(e[t+1:]>0) and abs(float(e.sum()))<1e-3,'exact full historical phase CE sign/support')
    return n,v,estimated


def _delta(x,j):
    a=x.coefficients[j];e=x.errors[j];g=x.gains[j]
    # Match Y36's gain * outer(X@z, e), then sum phases. No reassociation.
    return g[0]*(a[0,:,None]*e[0,None,:])+g[1]*(a[1,:,None]*e[1,None,:])


def _top(S,known,k):
    """Deterministic top-k plus known, next-score upper bound.
    Boundary ties selected by column order; omitted bound remains conservative.
    """
    n,v=S.shape;rows=[];upper=[]
    for i in range(n):
        if k>=v:
            ids=np.arange(v,dtype=np.int64);u=-np.inf
        else:
            row=S[i];part=np.partition(row,(v-k-1,v-k));th=part[v-k]
            greater=np.flatnonzero(row>th);equal=np.flatnonzero(row==th);chosen=np.concatenate([greater,equal[:k-len(greater)]])
            # Exact (k+1)-th score safely upper-bounds ALL omitted, including ties.
            ids=np.unique(np.concatenate([chosen,known]));u=float(part[v-k-1])
        rows.append(ids);upper.append(u)
    return tuple(rows),np.asarray(upper,np.float64)


def _known_extrema(E,known):
    v=E.shape[-1];mask=np.ones(v,dtype=bool);mask[known]=False
    if not mask.any():return None
    # Avoid a large all-candidates advanced-index copy: one phase at a time.
    lo=np.empty(E.shape[:2],np.float64);hi=lo.copy()
    for j in range(len(E)):
        for p in (0,1):
            row=E[j,p,mask];lo[j,p]=row.min();hi[j,p]=row.max()
    return lo,hi


def _bounded_candidate(S,x,j,rows,base_upper,extrema):
    n,v=S.shape;a=x.coefficients[j];e=x.errors[j];g=x.gains[j];m=np.empty(n,np.float64);cert=fall=work=0
    for i,ids in enumerate(rows):
        delta=g[0]*(a[0,i]*e[0,ids])+g[1]*(a[1,i]*e[1,ids]);values=S[i,ids]+delta;work+=len(ids)
        require(np.isfinite(values).all(),'finite candidate evaluated scores')
        yi=x.y[i];target=float(values[np.searchsorted(ids,yi)]);riv=float(values[ids!=yi].max())
        if len(ids)==v or extrema is None:
            cert+=1;m[i]=target-riv;continue
        lo,hi=extrema
        # Directed outward rounding at each multiply/add, exact operation tree
        # matches full forecast's two-term delta THEN add baseline. All omitted
        # columns outside known set; extrema may include top-k, which is safe.
        t0=_next(g[0]*_next(a[0,i]*(hi[j,0]if a[0,i]>=0 else lo[j,0])))
        t1=_next(g[1]*_next(a[1,i]*(hi[j,1]if a[1,i]>=0 else lo[j,1])))
        bound=_next(base_upper[i]+_next(t0+t1))
        if np.isfinite(bound) and riv>=bound:
            cert+=1;m[i]=target-riv
        else:
            z=S[i]+(g[0]*(a[0,i]*e[0])+g[1]*(a[1,i]*e[1]));require(np.isfinite(z).all(),'finite full fallback')
            target=float(z[yi]);z[yi]=-np.inf;m[i]=target-float(z.max());fall+=1;work+=v
    return m,cert,fall,work


def choose(x,*,quota=6,penalty=4.,top_k=32,method='bounded',byte_cap=134217728):
    n,v,allocated=eligible(x,byte_cap)
    require(method in ('bounded','dense','shortlist')and type(quota)is int and 1<=quota<=32 and type(top_k)is int and 1<=top_k<=256 and type(penalty)in (float,int)and np.isfinite(penalty)and penalty>=0,'bounded prospective selection')
    top_k=min(v,top_k)
    require(all(x.contexts.count(c)>=quota for c in (0,1)),'balanced current-old context quota')
    arrays=[('baseline',x.baseline),('coefficients',x.coefficients),('gains',x.gains),('errors',x.errors),('targets',x.y),('phase_targets',x.phase_targets)]
    input_pin={k:_shape_pin(a)for k,a in arrays}
    known=np.asarray(sorted(x.known_cols),dtype=np.int64);S=x.baseline.copy();y=x.y
    def shortlist_margin(A):
        q=A[:,known];ix=np.searchsorted(known,y);return _margin(q,ix)
    if method=='shortlist':start=shortlist_margin(S)
    else:start=_margin(S,y) if method=='dense' else _fast_margin(S,y)
    current=start.copy()
    extrema=_known_extrema(x.errors,known)if method=='bounded'else None
    chosen=[];recs=[];cert=fall=work=total=0
    for _ in range(quota):
        for context in (0,1):
            pool=[i for i in range(n)if x.contexts[i]==context and i not in chosen]
            require(pool,'current source inventory exhausted')
            if method=='bounded':rows,upper=_top(S,known,top_k)
            before=utility(current,start,penalty)
            values=[]
            for j in pool:
                if method=='bounded':m,c,f,w=_bounded_candidate(S,x,j,rows,upper,extrema);cert+=c;fall+=f;work+=w
                elif method=='dense':m=_margin(S+_delta(x,j),y);work+=n*v
                else:
                    e=x.errors[j];a=x.coefficients[j];g=x.gains[j];d=g[0]*(a[0,:,None]*e[0,known])+g[1]*(a[1,:,None]*e[1,known])
                    m=_margin(S[:,known]+d,np.searchsorted(known,y));work+=n*len(known)
                total+=n*v;values.append((utility(m,start,penalty),x.sources[j],j,m))
            # Identical donor stable lexical source tie-break, no held labels.
            u,s,j,m=min(values,key=lambda q:(-q[0],q[1]));S=S+_delta(x,j)
            check=shortlist_margin(S)if method=='shortlist'else (_margin(S,y)if method=='dense'else _fast_margin(S,y))
            require(np.array_equal(m,check),'selected forecast exact whole-matrix shadow')
            current=check;chosen.append(j);recs.append(dict(source=s,utility_gain=u-before,utility=u,margin_sha=_shape_pin(m)))
    final=current
    require(input_pin=={k:_shape_pin(a)for k,a in arrays},'forecast input changed during computation')
    return dict(method=method,baseline_kind=x.baseline_kind,projector_sha=x.projector_sha,source_receipt_shas=x.source_receipt_shas,source_count=n,vocab=v,known_cols=len(known),chosen=[x.sources[j]for j in chosen],receipts=recs,before=start.tolist(),after=final.tolist(),objective=utility(final,start,penalty)-utility(start,start,penalty),certified_rows=cert,fallback_rows=fall,score_cell_evaluations=work,dense_candidate_cells=total,logical_allocation_bound=allocated,input_sha=input_pin,authority=False,execution_permitted=False)
