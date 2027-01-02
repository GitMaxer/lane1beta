"""Detached solver extracted from C05 group_lab.py; exact code through solver()."""
import dataclasses, time
import numpy as np
P,N,U=1,-1,0
MODES=("clique","plex2","quasi80")
BUDGETS=(24,96,384)

@dataclasses.dataclass
class Work:
    states:int=0
    pairs:int=0
    preprocessing_pairs:int=0

def feasible(mode,size,missing,maxmiss):
    if mode=="clique": return missing==0
    if mode=="plex2": return maxmiss<=1
    if mode=="quasi80": return 5*missing<=size*(size-1)//2
    raise ValueError(mode)

def objective(group,missing):
    return len(group), -missing, tuple(-i for i in sorted(group))

def solver(a,mode,budget,method="exact",pair_cap=None):
    """Read only observed matrix; states are attempted one-vertex expansions.
    Pair inspections count actual comparisons during build; preproc separate.
    No optimality claimed unless completed traversal or exact structural bound.
    """
    t=time.perf_counter_ns()
    n=len(a)
    pos=(a==P).sum(1)
    neg=(a==N).sum(1)
    order=sorted(range(n),key=lambda i:(-int(pos[i]),int(neg[i]),i))
    w=Work(preprocessing_pairs=2*n*n)
    best=(); bm=0
    exhausted=False
    def read(u,v):
        nonlocal exhausted
        if pair_cap is not None and w.pairs>=pair_cap:
            exhausted=True;raise StopIteration
        w.pairs+=1;return a[u,v]
    def add(g,md,m,v):
        # pair comparisons explicit, early negative rejection
        d=[]; bad=False
        for u in g:
            r=read(u,v)
            if r==N: bad=True;break
            d.append(int(r==U))
        if bad:return None
        return tuple(x+y for x,y in zip(md,d))+(sum(d),), m+sum(d)
    def take(g,md,m):
        nonlocal best,bm
        if feasible(mode,len(g),m,max(md,default=0)) and objective(g,m)>objective(best,bm):
            best,bm=tuple(sorted(g)),m
    def dfs(g,md,m,cand):
        nonlocal exhausted
        if len(g)+len(cand)<len(best):return
        for j,v in enumerate(cand):
            if len(g)+len(cand)-j<len(best):break
            if w.states>=budget:
                exhausted=True;return
            w.states+=1
            z=add(g,md,m,v)
            if z is None:continue
            mm,miss=z; gg=g+(v,)
            if mode=="clique" and miss:continue
            if mode=="plex2" and max(mm)>1:continue
            # quasi is not hereditary: a sparse prefix may recover density.
            take(gg,mm,miss)
            tail=cand[j+1:]
            if mode=="quasi80" and 5*miss>(len(gg)+len(tail))*(len(gg)+len(tail)-1)//2:continue
            dfs(gg,mm,miss,tail)
            if exhausted:return
    if method=="exact":
        try:dfs((),(),0,order)
        except StopIteration:pass
    elif method in ("greedy","greedy_cached"):
        try:
            for start in order:
                if w.states>=budget:break
                w.states+=1
                g=(start,); md=(0,);m=0;take(g,md,m)
                remaining=set(order)-{start}; cache={}
                if method=="greedy_cached":
                    for v in remaining:
                        z=read(start,v);cache[v]=[int(z==N),int(z==P)]
                while remaining and w.states<budget:
                    rank=[]
                    for v in remaining:
                        if method=="greedy_cached":
                            nn,np_=cache[v]
                        else:
                            seen=[read(u,v) for u in g];nn=sum(x==N for x in seen);np_=sum(x==P for x in seen)
                        rank.append((nn,-np_,-int(pos[v]),int(neg[v]),v))
                    v=min(rank)[-1]; remaining.remove(v);w.states+=1
                    z=add(g,md,m,v)
                    if z is None:continue
                    mm,miss=z;gg=g+(v,)
                    if mode=="clique" and miss:continue
                    if mode=="plex2" and max(mm)>1:continue
                    g,md,m=gg,mm,miss;take(g,md,m)
                    if method=="greedy_cached":
                        for u in remaining:
                            z=read(v,u);cache[u][0]+=int(z==N);cache[u][1]+=int(z==P)
        except StopIteration:pass
        exhausted=True
    else: raise ValueError(method)
    assert w.states<=budget and (pair_cap is None or w.pairs<=pair_cap)
    return dict(group=best,unknown=bm,states=w.states,pairs=w.pairs,preprocessing_pairs=w.preprocessing_pairs,
                complete=not exhausted,status="observed_pairwise" if bm==0 else "hypothetical",
                wall_ns=time.perf_counter_ns()-t)

