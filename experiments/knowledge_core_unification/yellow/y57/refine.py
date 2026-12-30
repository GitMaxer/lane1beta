"""Balanced local exchange, exact evaluation of candidate utility."""
import itertools,math
import numpy as np
from selection import margins,utility
def refine(S,y,D,src,ctx,prior,q,eligible,initial,penalty=4.,limit=48):
    S=np.asarray(S,np.float64);D=np.asarray(D,np.float64);y=np.asarray(y,dtype=int);n,k=S.shape
    if D.shape!=(n,n,k) or len(src)!=n or len(set(src))!=n or len(ctx)!=n or not np.isfinite(D).all():raise ValueError("bounded exact source score panel")
    pool={c:tuple(i for i,s in enumerate(src)if ctx[i]==c and s in eligible)for c in prior}
    ids=tuple(sorted(src.index(s)for s in initial));m=margins(S,y)
    if len(set(ids))!=len(ids) or set(ids)-set(itertools.chain.from_iterable(pool.values())) or any(sum(ctx[i]==c for i in ids)!=q for c in prior):raise ValueError("exact qualified fixed balanced set")
    def value(A):return utility(S+np.sum(D[list(A)],axis=0),y,m,penalty)
    before=value(ids);score=before;changes=[];checks=0
    for _ in range(limit):
        v=[]
        for i in ids:
            for j in pool[ctx[i]]:
                if j not in ids:
                    alt=tuple(sorted((set(ids)-{i})|{j}));z=value(alt);checks+=1;v.append((z,alt,i,j))
        if not v:break
        z,alt,i,j=min(v,key=lambda x:(-x[0],tuple(src[i]for i in x[1])))
        if z<=score+1e-12:break
        changes.append(dict(remove=src[i],add=src[j],gain=z-score));ids=alt;score=z
    # Certify one-swap local optimum; if budget stop, state residual.
    max_swap=max([value(tuple(sorted((set(ids)-{i})|{j})))-score for i in ids for j in pool[ctx[i]]if j not in ids],default=0.)
    count=math.prod(math.comb(len(v),q)for v in pool.values());opt=None;optids=None
    if count<=10000:
        optids=min((tuple(sorted(itertools.chain.from_iterable(x)))for x in itertools.product(*(itertools.combinations(v,q)for v in pool.values()))),key=lambda a:(-value(a),tuple(src[i]for i in a)))
        opt=value(optids)
    def order(A):
        z=S.copy();remain=set(A);ordered=[]
        for _ in range(q):
            for c in prior:
                j=min((i for i in remain if ctx[i]==c),key=lambda i:(-utility(z+D[i],y,m,penalty),src[i]));z+=D[j];ordered.append(src[j]);remain.remove(j)
        return ordered
    def metrics(A):
        v=margins(S+np.sum(D[list(A)],axis=0),y);return dict(positive=int((v>0).sum()),lost_positive=int(((m>0)&(v<=0)).sum()),recovered=int(((m<=0)&(v>0)).sum()))
    result=dict(initial=list(initial),refined=order(ids),exchanges=changes,initial_utility=before,refined_utility=score,gain=score-before,local_max_gain=max_swap,locally_optimal=max_swap<=1e-12,checks=checks,balanced_sets=count,exhaustive_utility=opt,exhaustive_order=order(optids)if optids is not None else None,initial_metrics=metrics(tuple(sorted(src.index(s)for s in initial))),refined_metrics=metrics(ids),execution_permitted=False)
    if opt is not None and opt<score-1e-10:raise RuntimeError("exhaustive reference mismatch")
    return result
