"""Detached capacity probes on observed native first reads; training-only fit."""
import numpy as np,math
from collections import defaultdict
def req(v,m):
    if not v:raise RuntimeError(m)
def unit(X):
    n=np.linalg.norm(X,axis=1,keepdims=True)
    req(np.isfinite(X).all()and np.all(n>0),"nonzero eventful actual views")
    return X/n
def measure(rows):
    req(len(rows)==40 and len({r["key"]for r in rows})==40,"fixed actual train/held source inventory")
    train=[r for r in rows if r["split"]=="train"];held=[r for r in rows if r["split"]!="train"]
    req(len(train)==24 and len(held)==16,"exact corpus")
    labels=rows[0]["labels"];req(len(labels)==4 and all(r["labels"]==labels and r["target"]in labels for r in rows),"fixed training supported labels")
    # Keep unavailable actual physical reads out of detached fitting, count/refuse them.
    tr=[r for r in train if r["eventful"]];he=[r for r in held if r["eventful"]]
    req(tr and he and {r["target"]for r in tr}==set(labels),"all training classes actually eventful")
    X=unit(np.array([r["read"]for r in tr],float));H=unit(np.array([r["read"]for r in he],float));Y=np.array([labels.index(r["target"])for r in tr],int)
    T=np.array([labels.index(r["target"])for r in he],int);K=X@X.T
    nearest=Y[(H@X.T).argmax(1)]
    preds={"nearest":nearest}
    # Training-only normalized feature ridge in dual form, fixed penalties.
    for lam in (.001,.1):
        alpha=np.linalg.solve(K+lam*np.eye(len(X)),np.eye(4)[Y])
        preds["ridge_"+str(lam)]=(H@X.T@alpha).argmax(1)
    actual=np.array([labels.index(r["winner"])if r["winner"]in labels else -1 for r in he])
    restricted=np.array([np.argmax(r["four"])for r in he])
    preds.update(native_full=actual,native_four_restricted=restricted)
    out={"train_eventful":len(tr),"held_eventful":len(he),"train_total":len(train),"held_total":len(held),"dimension":int(X.shape[1]),"train_rank":int(np.linalg.matrix_rank(X,tol=1e-6)),"results":{}}
    for k,p in preds.items():
        corr=p==T
        out["results"][k]={"held_correct":int(corr.sum()),"wrapper":int(sum(v and r["split"]=="held_wrapper" for r,v in zip(he,corr))),"inverse":int(sum(v and r["split"]=="held_inverse_combo" for r,v in zip(he,corr)))}
    def k(r):return(r["role"],r["identity"],r["context"])
    by=defaultdict(list)
    for i,r in enumerate(tr):by[k(r)].append(i)
    same=[];opposite=[]
    for i,r in enumerate(he):
        ks=k(r);other=[j for j,t in enumerate(tr)if k(t)[:2]==ks[:2]and k(t)[2]!=ks[2]]
        if ks in by and other:
            same.append(max(float(H[i]@X[j])for j in by[ks]))
            opposite.append(max(float(H[i]@X[j])for j in other))
    def avg(a):return float(np.mean(a))if a else None
    out["same_cue_context"]={"n":len(same),"mean_same":avg(same),"mean_opposite":avg(opposite),"same_more_similar":sum(a>b for a,b in zip(same,opposite))}
    return out
