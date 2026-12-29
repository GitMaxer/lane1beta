"""Finite field compositional query candidates: no hidden role or output order."""
import json
from itertools import product, permutations, combinations
from collections import Counter, defaultdict
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier

AXES=(4,5,3); CARDS=(5,5,2,5,5,5,5)
SEEDS=(6101,6107,6113,6121,6131,6133,6143,6151)
X=np.array(list(product(*(range(n) for n in AXES))),dtype=int)
F=np.concatenate([np.eye(n,dtype=int)[X[:,i]] for i,n in enumerate(AXES)],axis=1)
SUB=tuple(s for k in range(4) for s in combinations(range(3),k))

def world(seed):
    r=np.random.default_rng(seed)
    maps=[r.permutation(n) for n in CARDS]
    a=r.permutation(4);b=r.permutation(5);c=r.permutation(3)
    # Independent categorical relabelings prevent a direct numeric-order oracle.
    local_b=r.integers(0,5,(4,5));local_c=r.integers(0,5,(4,3))
    random=r.integers(0,5,len(X)); sparse=r.integers(0,5,(5,3))
    Y=[]
    for idx,(i,j,k) in enumerate(X):
        row=[a[i],(a[i]+b[j])%5,(i%2)^(k%2),
             (local_b[i,j]+local_c[i,k])%5,
             int(sparse[j,k]) if i==0 else b[j],random[idx],(a[i]+b[j])%5]
        copy=row.copy(); copy[-1]=(copy[-1]+1)%5
        Y.append([[maps[r][x] for r,x in enumerate(z)] for z in [row,copy]])
    p=r.permutation(60)
    return np.asarray(Y),p[:24],p[24:36],p[36:]

def rref(A,p):
    A=A.copy()%p; piv=[]; row=0
    for col in range(A.shape[1]-1):
        ids=np.flatnonzero(A[row:,col])
        if not len(ids): continue
        j=row+ids[0];A[[row,j]]=A[[j,row]]
        A[row]=A[row]*pow(int(A[row,col]),-1,p)%p
        mask=np.arange(len(A))!=row;A[mask]=(A[mask]-A[mask,col,None]*A[row])%p
        piv.append(col);row+=1
        if row==len(A): break
    return A,piv

def solve_predict(features,labels,qs,p):
    A,cols=rref(np.column_stack([features,labels]),p)
    if np.any((A[:,:-1]==0).all(1)&(A[:,-1]!=0)): return None
    Q=qs.copy()%p;vals=np.zeros(len(Q),int)
    for row,col in enumerate(cols):
        coef=Q[:,col].copy();Q=(Q-coef[:,None]*A[row,:-1])%p
        vals=(vals+coef*A[row,-1])%p
    vals[np.any(Q!=0,axis=1)]=-1
    return vals

def candidate_arrays(ids,y,p,validation,vtruth):
    # Actual source events must agree for each observable input.
    if len(ids)<2 or np.any(y[:,0]!=y[:,1]): return []
    candidates=[]
    observed=y[:,0]
    for tail in permutations(range(1,p)):
        perm=np.array((0,)+tail);inv=np.argsort(perm)
        q=solve_predict(F[ids],perm[observed],F,p)
        if q is None:continue
        known=q>=0;q[known]=inv[q[known]]
        v=q[validation];accepted=v>=0
        if np.any(accepted & ((v!=vtruth[:,0])|(v!=vtruth[:,1]))): continue
        candidates.append(q)
    return candidates

def consensus(candidates):
    if not candidates:return np.full(60,-1,int)
    Q=np.asarray(candidates);a=Q[0].copy()
    a[np.any(Q!=a,axis=0)]=-1
    return a

def global_alg(ids,y,p,validation,vtruth):
    return consensus(candidate_arrays(ids,y,p,validation,vtruth))

def local_alg(ids,y,p,validation,vtruth):
    # Prefer global if it explains any heldout validation and has no conflict.
    global_candidates=candidate_arrays(ids,y,p,validation,vtruth)
    if global_candidates:
        gp=consensus(global_candidates)
        if np.any(gp[validation]>=0): return gp
    if np.any(y[:,0]!=y[:,1]): return np.full(60,-1,int)
    candidates=[]
    for axis,n in enumerate(AXES):
        q=np.full(60,-1,int); valid=True
        for g in range(n):
            im=X[ids,axis]==g; vm=X[validation,axis]==g
            if im.sum()<2: continue # no unsupported local chart
            if not vm.any(): continue # no validation of this chart
            cs=candidate_arrays(ids[im],y[im],p,validation[vm],vtruth[vm])
            if not cs:
                valid=False;break
            pred=consensus(cs);q[X[:,axis]==g]=pred[X[:,axis]==g]
        if valid and np.count_nonzero(q[validation]>=0)>=3:
            candidates.append(q)
    return consensus(candidates)

def lookup(ids,y,validation,vtruth):
    if np.any(y[:,0]!=y[:,1]):return np.full(60,-1,int)
    candidates=[]
    for subset in SUB:
        table=defaultdict(list)
        for i,yy in zip(ids,y[:,0]):table[tuple(X[i,list(subset)])].append(yy)
        if any(len(set(vals))>1 for vals in table.values()):continue
        q=np.array([table[tuple(X[i,list(subset)])][0] if len(table[tuple(X[i,list(subset)])])>=2 else -1 for i in range(60)])
        v=q[validation];sel=v>=0
        if np.any(sel & ((v!=vtruth[:,0])|(v!=vtruth[:,1]))):continue
        candidates.append(q)
        # Existence of lower-order globally compatible hypotheses does not justify
        # considering more expressive axes solely to force a prediction.
        if np.any(q>=0):break
    return consensus(candidates)

def dense(ids,y,p,validation,vtruth,kind):
    if np.any(y[:,0]!=y[:,1]):return np.full(60,-1,int),np.full(60,-1,int)
    yy=y[:,0]
    if len(set(yy))==1:
        pred=np.full(60,yy[0]);confidence=np.ones(60)
    else:
        model=LogisticRegression(C=1,max_iter=400) if kind=='logistic' else ExtraTreesClassifier(n_estimators=64,random_state=123,n_jobs=1,min_samples_leaf=1)
        model.fit(F[ids],yy)
        proba=model.predict_proba(F);pred=model.classes_[proba.argmax(1)];confidence=proba.max(1)
    # Fixed validation-only candidate thresholds from observed validation confidence.
    valid=[]
    for t in sorted(set(confidence[validation])):
        select=confidence[validation]>=t
        if select.sum()>=3 and np.all(pred[validation][select]==vtruth[:,0][select]) and np.all(pred[validation][select]==vtruth[:,1][select]):
            valid.append(t)
    gated=np.where(confidence>=min(valid),pred,-1) if valid else np.full(60,-1,int)
    return pred,gated

def score(q,truth,ids):
    p=q[ids,None]; y=truth[ids]
    return [int(np.sum(p==y)),int(np.sum((p>=0)&(p!=y))),int(np.sum(np.broadcast_to(p<0,y.shape)))]

def run(seed):
    y,fit,val,test=world(seed)
    assert len(set(fit)|set(val)|set(test))==60 and not set(fit)&set(test)
    for budget in (12,24):
        ids=fit[:budget]
        rec={'seed':seed,'budget':budget,'test_pairs':2*len(test)}
        for r,p in enumerate(CARDS):
            truth=y[:,:,r]
            models={'lookup':lookup(ids,truth[ids],val,truth[val]),
                    'global_algebra':global_alg(ids,truth[ids],p,val,truth[val]),
                    'local_algebra':local_alg(ids,truth[ids],p,val,truth[val])}
            for m in ['logistic','extra_trees']:
                models[m],models[m+'_gated']=dense(ids,truth[ids],p,val,truth[val],m)
            rec[str(r)]={k:score(q,truth,test) for k,q in models.items()}
        yield rec

if __name__=='__main__':
    for s in SEEDS:
        for record in run(s): print(json.dumps(record,sort_keys=True,separators=(',',':')),flush=True)
