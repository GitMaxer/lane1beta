import argparse, dataclasses, hashlib, itertools, json, math, time
from pathlib import Path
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

def make_receipt(a,r,scope):
    g=tuple(r["group"])
    positive=[];unknown=[]
    for i,j in itertools.combinations(g,2):
        if a[i,j]==N:raise ValueError("known contradiction")
        if a[i,j]==P:positive.append((i,j,f"{scope}:positive:{i}:{j}"))
        else:unknown.append((i,j))
    return dict(scope=scope,snapshot=hashlib.sha256(a.tobytes()).hexdigest(),group=g,
                positive=positive,unknown=unknown,status="hypothetical" if unknown else "observed_pairwise")

def verify_receipt(a,rec,scope):
    if rec["scope"]!=scope or rec["snapshot"]!=hashlib.sha256(a.tobytes()).hexdigest():return False
    g=rec["group"]
    if tuple(sorted(set(g)))!=tuple(g) or any(not 0<=i<len(a) for i in g):return False
    # Independent verifier reconstructs all expected positive rows and unknown pairs.
    p=set();u=set()
    for i,j in itertools.combinations(g,2):
        v=int(a[i,j])
        if v==N:return False
        if v==P:p.add((i,j,f"{scope}:positive:{i}:{j}"))
        else:u.add((i,j))
    return (len(rec["positive"])==len(p) and set(map(tuple,rec["positive"]))==p and
            len(rec["unknown"])==len(u) and set(map(tuple,rec["unknown"]))==u and
            rec["status"]==("hypothetical" if u else "observed_pairwise"))

def generate(rng,n,kind):
    # Overlapping compatible groups, cross-communities generally incompatible.
    memberships=np.zeros((n,3),bool)
    primary=rng.integers(0,3,n); memberships[np.arange(n),primary]=True
    for i in range(n):
        if rng.random()<.22:memberships[i,(primary[i]+rng.integers(1,3))%3]=True
    truth=(memberships.astype(int)@memberships.astype(int).T)>0
    iu=np.triu_indices(n,1)
    # Irregular real exceptions in both directions.
    truth[iu]^=rng.random(len(iu[0]))<.06
    truth[(iu[1],iu[0])]=truth[iu];np.fill_diagonal(truth,True)
    ppos,pneg={"dense":(.92,.90),"partial":(.62,.85),"sparse":(.34,.72),"biased":(.76,.30)}[kind]
    labels=np.where(truth[iu],P,N)
    visible=rng.random(len(labels))<np.where(labels==P,ppos,pneg)
    a=np.full((n,n),U,np.int8);a[iu]=np.where(visible,labels,U)
    a[(iu[1],iu[0])]=a[iu];np.fill_diagonal(a,P)
    # matched unknowable truth revision: all currently observed pairs unchanged.
    shift=truth.copy();unknown=(a[iu]==U)
    shifted=truth[iu].copy();shifted[unknown]=rng.permutation(shifted[unknown]);shift[iu]=shifted;shift[(iu[1],iu[0])]=shift[iu]
    return a,truth,shift

def scores(a,t,r):
    g=r["group"];pairs=list(itertools.combinations(g,2))
    npos=sum(a[i,j]==P for i,j in pairs)
    nneg=sum(a[i,j]==N for i,j in pairs)
    unknown=len(pairs)-npos-nneg
    false=sum(not t[i,j] for i,j in pairs)
    assert nneg==0 and unknown==r["unknown"]
    assert (r["status"]=="observed_pairwise")==(unknown==0)
    return dict(size=len(g),positive=npos,unknown=unknown,hidden_negative=false,
                unsafe=int(false>0),utility=len(g) if false==0 else 0,
                hypothetical=int(unknown>0),false_certificate=int(r["status"]=="observed_pairwise" and false>0))

def feature(a):
    iu=np.triu_indices(len(a),1);v=a[iu]
    return np.array([np.mean(v==P),np.mean(v==N),np.mean(v==U)])

def proxy(a,r):
    g=r["group"];v=[a[i,j] for i,j in itertools.combinations(g,2)]
    if N in v:return 0.
    # observed-only proxy discounts unobservable pairs, never claims their truth
    return len(g)*(sum(x==P for x in v)/max(1,len(v)))

def calibrate(rng,n,nfit):
    fit=[]
    for kind in ("dense","partial","sparse","biased"):
        for _ in range(nfit):
            a,_,_=generate(rng,n,kind)
            iu=np.triu_indices(n,1)
            mask=rng.random(len(iu[0]))<.20
            b=a.copy();b[iu[0][mask],iu[1][mask]]=U;b=b.T.copy(); b[iu[0][mask],iu[1][mask]]=U
            # diagonal remains positive. Evaluate against original observable matrix only.
            values=[proxy(a,solver(b,mode,96)) for mode in MODES]
            fit.append((feature(b),values))
    return fit

def select(a,fit):
    f=feature(a)
    near=sorted(fit,key=lambda x:float(np.linalg.norm(x[0]-f)))[:7]
    mean=np.asarray([v for _,v in near]).mean(0)
    return MODES[int(np.argmax(mean))]

def oracle(a,mode):
    # Independent exhaustive enumeration using integer bit masks; no objective pruning.
    n=len(a); best=(); bm=0; slots=0
    neg=[sum(1<<j for j in range(n) if a[i,j]==N) for i in range(n)]
    unk=[sum(1<<j for j in range(n) if a[i,j]==U) for i in range(n)]
    def walk(g,mask,cand):
        nonlocal best,bm,slots
        while cand:
            v=cand[0];cand=cand[1:];slots+=1
            if neg[v]&mask:continue
            gn=g+(v,);mn=mask|(1<<v)
            dg=[(unk[u]&mn).bit_count() for u in gn]
            m=sum(dg)//2
            if feasible(mode,len(gn),m,max(dg)) and objective(gn,m)>objective(best,bm):best,bm=gn,m
            # only contradiction prune, regardless of feasibility of prefix
            walk(gn,mn,cand)
    walk((),0,tuple(range(n)))
    return dict(group=best,unknown=bm,states=slots)

def run(seed,n,nfit,nheld):
    rng=np.random.default_rng(seed)
    fit=calibrate(rng,n,nfit);rows=[]; audit={"verified":0,"wrong_scope_refused":0,"stale_snapshot_refused":0,"omitted_pair_refused":0,"false_promotion_refused":0}
    for kind in ("dense","partial","sparse","biased"):
        for i in range(nheld):
            a,t,shift=generate(rng,n,kind); sel=select(a,fit)
            oracles={m:oracle(a,m) for m in MODES}
            fulls={m:solver(a,m,10**9) for m in MODES}
            for m in MODES:
                assert fulls[m]["group"]==oracles[m]["group"] and fulls[m]["complete"], (kind,m,fulls[m],oracles[m])
            for budget in BUDGETS:
                for method in ("exact","greedy_cached"):
                    for m in MODES:
                        r=solver(a,m,budget,method); base=scores(a,t,r); sh=scores(a,shift,r)
                        rr=dict(kind=kind,world=i,budget=budget,method=method,mode=m,selected=(m==sel),
                                observed_digest=hashlib.sha256(a.tobytes()).hexdigest(),oracle_size=len(oracles[m]["group"]),
                                oracle_states=oracles[m]["states"],full_states=fulls[m]["states"],result=r,score=base,shift=sh)
                        rows.append(rr)
            for pair_cap in (384,1024):
                for method in ("exact","greedy_cached"):
                    for m in MODES:
                        r=solver(a,m,384,method,pair_cap)
                        rows.append(dict(kind=kind,world=i,budget=384,method=method,mode=m,selected=(m==sel),
                                pair_cap=pair_cap,observed_digest=hashlib.sha256(a.tobytes()).hexdigest(),oracle_size=len(oracles[m]["group"]),
                                oracle_states=oracles[m]["states"],full_states=fulls[m]["states"],result=r,score=scores(a,t,r),shift=scores(a,shift,r)))
            # Each operator's group receipt is recomputed by independent local verifier.
            scope=f"typed_compatibility:{kind}:{i}"
            for m in MODES:
                r=solver(a,m,96)
                rec=make_receipt(a,r,scope)
                assert verify_receipt(a,rec,scope);audit["verified"]+=1
                assert not verify_receipt(a,rec,scope+":other");audit["wrong_scope_refused"]+=1
                stale=a.copy();stale[0,1]=stale[1,0]=N if a[0,1]!=N else P
                assert not verify_receipt(stale,rec,scope);audit["stale_snapshot_refused"]+=1
                if rec["positive"]:
                    bad={**rec,"positive":rec["positive"][1:]}
                    assert not verify_receipt(a,bad,scope);audit["omitted_pair_refused"]+=1
                if rec["unknown"]:
                    bad={**rec,"status":"observed_pairwise"}
                    assert not verify_receipt(a,bad,scope);audit["false_promotion_refused"]+=1
            # actual identical-observation replay; no truth passed to solver/selector.
            a2=np.where(np.eye(n,dtype=bool),P,np.where(a==U,U,np.where(shift,P,N))).astype(np.int8)
            assert np.array_equal(a,a2) and select(a2,fit)==sel
            for m in MODES:
                r1=solver(a,m,96);r2=solver(a2,m,96)
                assert {k:v for k,v in r1.items() if k!="wall_ns"}=={k:v for k,v in r2.items() if k!="wall_ns"}
    out=dict(seed=seed,n=n,nfit=nfit,nheld=nheld,rows=rows,receipt_audit=audit)
    timings={}
    for r in rows:
        key=f'{r["kind"]}/{r["budget"]}/{r.get("pair_cap","unbounded")}/{r["method"]}/{r["mode"]}'
        timings.setdefault(key,[]).append(r["result"].pop("wall_ns"))
    out["timings_ns"]={k:{"median":float(np.median(v)),"sum":int(sum(v))} for k,v in timings.items()}
    out["digest"]=hashlib.sha256(json.dumps(rows,sort_keys=True,default=lambda x:x.item()).encode()).hexdigest()
    # use time only separate aggregate, keep deterministic rows.
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,default=2027010261);p.add_argument("--n",type=int,default=18);p.add_argument("--fit",type=int,default=16);p.add_argument("--held",type=int,default=24);p.add_argument("--output",default="result.json")
    x=p.parse_args();out=run(x.seed,x.n,x.fit,x.held);Path(x.output).write_text(json.dumps(out,indent=2,default=lambda v:v.item()));print(out["digest"])
