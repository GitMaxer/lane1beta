"""Separate direct objective and combinatorial certificate check."""
import itertools,math
import numpy as np
def check(S,y,D,src,ctx,prior,q,eligible,out):
    N=len(src);I=np.arange(len(y));mask=np.ones(S.shape,bool);mask[I,y]=False
    m=S[I,y]-np.where(mask,S,-np.inf).max(axis=1)
    def score(ids):
        v=S.copy()
        for i in sorted(ids):v+=D[i]
        a=v[I,y]-np.where(mask,v,-np.inf).max(axis=1)
        return float(-sum(np.logaddexp(0.,-x)for x in a)-4*sum(max(min(x,.05)-z,0.)for x,z in zip(m,a)if x>0))
    pools={c:[i for i in range(N)if ctx[i]==c and src[i]in eligible]for c in prior}
    a=[src.index(s)for s in out["initial"]];b=[src.index(s)for s in out["refined"]]
    assert len(set(b))==len(b) and all(sum(i in pools[c]for i in b)==q for c in prior)
    err=max(abs(score(a)-out["initial_utility"]),abs(score(b)-out["refined_utility"]));assert err<1e-10
    swaps=[score(set(b)-{i}|{j})-score(b)for i in b for j in pools[ctx[i]]if j not in b]
    mx=max(swaps,default=0.)
    assert abs(mx-out["local_max_gain"])<1e-10
    count=math.prod(math.comb(len(v),q)for v in pools.values());n=0
    if count<=10000:
        best=-np.inf
        for parts in itertools.product(*(itertools.combinations(v,q)for v in pools.values())):
            best=max(best,score(itertools.chain.from_iterable(parts)));n+=1
        assert n==count and abs(best-out["exhaustive_utility"])<1e-10
    return dict(independent_swap_checks=len(swaps),independent_exhaustive_checks=n,objective_max_delta=err)
