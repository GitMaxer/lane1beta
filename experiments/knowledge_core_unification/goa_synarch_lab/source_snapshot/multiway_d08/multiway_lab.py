"""Finite typed observed join kernels; no global truth, source authority or writes."""
from dataclasses import dataclass,asdict,replace
from pathlib import Path
from itertools import product,permutations
import hashlib,json,time,random,math
from collections import defaultdict
FAMILIES=("path3","path4","triangle","square")
REGIMES=("sparse","dense","skew","fanout")
CAPS=(32768,262144,10000000)
class Limit(Exception):pass
class Meter:
    def __init__(self,cap):self.cap=cap;self.total=0;self.c={k:0 for k in ("index","plan","intersection","join","semijoin","output")}
    @property
    def work(self):return self.total
    def pay(self,k,n=1):
        if self.work+n>self.cap:raise Limit
        self.c[k]+=n;self.total+=n
@dataclass(frozen=True)
class Scope:
    context:str;domains:tuple[int,...];relations:tuple[tuple[int,int,tuple[tuple[int,int],...]],...]
    def __post_init__(self):
        if type(self.context)is not str or not self.context or type(self.domains)is not tuple or not 3<=len(self.domains)<=4 or any(type(n)is not int or n<1 for n in self.domains)or type(self.relations)is not tuple:raise ValueError("invalid finite typed scope")
        seen=set()
        for a,b,rows in self.relations:
            if type(a)is not int or type(b)is not int or not 0<=a<b<len(self.domains)or (a,b)in seen or type(rows)is not tuple:raise ValueError("invalid typed relation")
            seen.add((a,b))
            if any(type(r)is not tuple or len(r)!=2 or any(type(v)is not int for v in r)or not 0<=r[0]<self.domains[a]or not 0<=r[1]<self.domains[b]for r in rows)or len(set(rows))!=len(rows):raise ValueError("invalid or duplicate observed pair")
    @property
    def version(self):return hashlib.sha256(json.dumps(asdict(self),sort_keys=True).encode()).hexdigest()
@dataclass(frozen=True)
class Query:
    context:str;version:str;purpose:str

def fixture(rng,family,regime,n,shift=False):
    k=3 if family in ("path3","triangle")else 4
    ds=tuple(max(3,n-(i%3)*max(1,n//4))if shift else n for i in range(k))
    edge=list(zip(range(k-1),range(1,k)))+([(0,k-1)]if family in ("triangle","square")else [])
    rel=[]
    for ei,(a,b) in enumerate(edge):
        rows=[]
        for x,y in product(range(ds[a]),range(ds[b])):
            if regime=="sparse":p=.10
            elif regime=="dense":p=.80
            elif regime=="skew":p=.90 if x<max(1,ds[a]//5)else .035
            else:
                # fanout mismatch: local marginal supports remain but correlations
                # differ across adjacent edges; no hidden answer-dependent pruning.
                p=.80 if ((x%3)==(y%3))==(ei%2==0) else .03
            if shift and ei%2:p=min(.98,p*1.6)
            if rng.random()<p:rows.append((x,y))
        rel.append((a,b,tuple(rows)))
    return Scope("scope",ds,tuple(rel))

def build(s,m,rels=None):
    raw=s.relations if rels is None else rels;idx={};unary={}
    for a,b,rows in raw:
        ab=defaultdict(set);ba=defaultdict(set)
        for x,y in rows:
            m.pay("index",3);ab[x].add(y);ba[y].add(x)
        idx[a,b]=ab;idx[b,a]=ba;unary[a,b]=set(ab);unary[b,a]=set(ba)
        m.pay("index",len(ab)+len(ba))
    return idx,unary

def emit(assignment,purpose,out,m):
    m.pay("output",1 if purpose=="count"else len(assignment)+1)
    if purpose=="all":out.append(tuple(assignment))

def intersect(sets,m):
    if not sets:return ()
    m.pay("intersection",len(sets))
    a=min(sets,key=len);out=[]
    for v in a:
        m.pay("intersection");good=True
        for b in sets:
            if b is a:continue
            m.pay("intersection")
            if v not in b:good=False;break
        if good:out.append(v)
    return out

def multiway(s,m,purpose,order):
    idx,unary=build(s,m);n=len(s.domains);neighbors={a:tuple(sorted(b for x,b in idx if x==a))for a in range(n)}
    if order=="degree":
        # static visible support size and degree, no hidden count.
        m.pay("plan",sum(len(v)for v in neighbors.values())+n*n)
        order=tuple(sorted(range(n),key=lambda a:(min((len(unary[a,b])for b in neighbors[a]),default=s.domains[a]),-len(neighbors[a]),a)))
    elif order=="natural":order=tuple(range(n))
    elif order=="reverse":order=tuple(reversed(range(n)))
    assignment=[-1]*n;out=[];count=0
    def visit(depth):
        nonlocal count
        m.pay("join")
        if depth==n:count+=1;emit(assignment,purpose,out,m);return
        v=order[depth];sets=[]
        for u in neighbors[v]:
            m.pay("join")
            sets.append(idx[u,v].get(assignment[u],set()) if assignment[u]>=0 else unary[v,u])
        for x in intersect(sets,m):
            assignment[v]=x;visit(depth+1)
        assignment[v]=-1
    visit(0);return count,out

def semijoin_reduce(s,m):
    # Iterate deterministic directed support pruning to fixed point.
    # Acyclic two-pass semijoin is sufficient; this general fixed-point version
    # also supports cyclic scopes and retains exact observed join.
    rels=[(a,b,list(rows))for a,b,rows in s.relations]
    if len(rels)==len(s.domains)-1:
        # Exact two-pass path semijoin, stronger than a fixed-point repeated sweep.
        def prune(i,j,side_i,side_j):
            a,b,rows=rels[i];other=rels[j][2];support=set()
            for v in other:m.pay("semijoin");support.add(v[side_j])
            keep=[]
            for v in rows:
                m.pay("semijoin")
                if v[side_i] in support:keep.append(v)
            rels[i]=(a,b,keep)
        for i in reversed(range(len(rels)-1)):prune(i,i+1,1,0)
        for i in range(1,len(rels)):prune(i,i-1,0,1)
        return tuple((a,b,tuple(r))for a,b,r in rels)
    while True:
        support={}
        for i,(a,b,rows)in enumerate(rels):
            aa=set();bb=set()
            for x,y in rows:m.pay("semijoin",2);aa.add(x);bb.add(y)
            support[i,a]=aa;support[i,b]=bb
        changed=False;new=[]
        for i,(a,b,rows)in enumerate(rels):
            ca=[z for (j,v),z in support.items()if j!=i and v==a];cb=[z for(j,v),z in support.items()if j!=i and v==b]
            kept=[]
            for x,y in rows:
                m.pay("semijoin")
                ok=True
                for z in ca:
                    m.pay("semijoin")
                    if x not in z:ok=False;break
                if ok:
                    for z in cb:
                        m.pay("semijoin")
                        if y not in z:ok=False;break
                if ok:kept.append((x,y))
            changed|=len(kept)!=len(rows);new.append((a,b,kept))
        rels=new
        if not changed:return tuple((a,b,tuple(r))for a,b,r in rels)

def binary(s,m,purpose,semijoin=False):
    rels=semijoin_reduce(s,m)if semijoin else s.relations;idx,_=build(s,m,rels);n=len(s.domains)
    # Strong indexed plan: smallest relation start, then bound-both filters,
    # then connected expansion with lowest visible average fanout.
    m.pay("plan",len(rels)*len(rels));remaining=list(rels);first=min(remaining,key=lambda r:(len(r[2]),r[0],r[1]));remaining.remove(first)
    bound={first[0],first[1]};plan=[first]
    while remaining:
        def key(r):
            a,b,rows=r;nb=int(a in bound)+int(b in bound)
            avg=len(rows)/max(1,len(idx[a,b]) if a in bound else len(idx[b,a]))
            return (-nb,avg,len(rows),a,b)
        nxt=min(remaining,key=key);remaining.remove(nxt);plan.append(nxt);bound.update(nxt[:2])
    # Stream binary-index nested-loop plan; intermediate prefixes are not
    # materialized as full relation tables, a strong memory-saving control.
    out=[];count=0;assignment=[-1]*n
    def visit(i):
        nonlocal count
        m.pay("join")
        if i==len(plan):count+=1;emit(assignment,purpose,out,m);return
        a,b,rows=plan[i];x,y=assignment[a],assignment[b]
        if x>=0 and y>=0:
            m.pay("intersection")
            if y in idx[a,b].get(x,set()):visit(i+1)
        elif x>=0 or y>=0:
            u,v,val=(a,b,x)if x>=0 else(b,a,y);m.pay("join")
            for z in idx[u,v].get(val,()):
                m.pay("join");assignment[v]=z;visit(i+1)
            assignment[v]=-1
        else:
            for x,y in rows:
                m.pay("join",2);assignment[a]=x;assignment[b]=y;visit(i+1)
            assignment[a]=assignment[b]=-1
    visit(0);return count,out

def factor_count(s,m,family):
    idx,unary=build(s,m);n=len(s.domains)
    sep={"path3":(1,),"path4":(1,2),"triangle":(0,1),"square":(0,2)}[family];free=tuple(a for a in range(n)if a not in sep)
    m.pay("plan",n*n);neighbors={a:tuple(sorted(b for x,b in idx if x==a))for a in range(n)}
    if len(sep)==2 and (sep[0],sep[1])in idx:
        keys=((x,y)for x,ys in idx[sep[0],sep[1]].items()for y in ys)
    else:
        keys=product(*(range(s.domains[a])for a in sep))
        if len(sep)==2:
            cart=s.domains[sep[0]]*s.domains[sep[1]];best=None
            for v in free:
                if set(neighbors[v])!=set(sep):continue
                estimate=0
                for x in range(s.domains[v]):m.pay("plan");estimate+=len(idx[v,sep[0]].get(x,()))*len(idx[v,sep[1]].get(x,()))
                if estimate<cart and (best is None or estimate<best[0]):best=(estimate,v)
            if best is not None:
                v=best[1];keyset=set()
                for x in range(s.domains[v]):
                    m.pay("join")
                    for a,b in product(idx[v,sep[0]].get(x,()),idx[v,sep[1]].get(x,())):m.pay("join");keyset.add((a,b))
                keys=keyset
    count=0
    for key in keys:
        m.pay("join",len(sep)+1);fixed=dict(zip(sep,key));card=1
        for v in free:
            cs=[]
            for u in neighbors[v]:
                m.pay("join");cs.append(idx[u,v].get(fixed[u],set()))
            card*=len(intersect(cs,m));m.pay("join")
            if card==0:break
        count+=card;m.pay("output")
    return count,[]

def tree_count(s,m):
    # Exact acyclic path sum-product dynamic programming over actual edges.
    idx,_=build(s,m);n=len(s.domains);dp=[1]*s.domains[-1];m.pay("join",len(dp))
    for a in reversed(range(n-1)):
        nd=[]
        for x in range(s.domains[a]):
            m.pay("join");v=0
            for y in idx[a,a+1].get(x,()):m.pay("join");v+=dp[y]
            nd.append(v)
        dp=nd
    m.pay("output",len(dp));return sum(dp),[]

def oracle(s):
    rel=[(a,b,set(rows))for a,b,rows in s.relations]
    return tuple(t for t in product(*(range(n)for n in s.domains))if all((t[a],t[b])in z for a,b,z in rel))

def run_method(s,q,family,method,cap,order=None):
    m=Meter(cap);start=time.perf_counter_ns()
    k=3 if family in ("path3","triangle")else 4
    expected_edges=set(zip(range(k-1),range(1,k)))|({(0,k-1)}if family in ("triangle","square")else set())
    if family not in FAMILIES or len(s.domains)!=k or {(a,b)for a,b,_ in s.relations}!=expected_edges or (q.context,q.version)!=(s.context,s.version)or q.purpose not in ("count","all"):return dict(status="refused",count=None,tuples=None,work=0,cost=m.c,wall_ns=0)
    try:
        if method=="multiway":count,out=multiway(s,m,q.purpose,order)
        elif method=="binary":count,out=binary(s,m,q.purpose,False)
        elif method=="binary_semijoin":count,out=binary(s,m,q.purpose,True)
        elif method=="factor_count" and q.purpose=="count":count,out=factor_count(s,m,family)
        elif method=="tree_count" and q.purpose=="count" and family.startswith("path"):count,out=tree_count(s,m)
        else:return dict(status="refused",count=None,tuples=None,work=0,cost=m.c,wall_ns=0)
        return dict(status="exact_finite_observed",count=count,tuples=tuple(out)if q.purpose=="all"else None,work=m.work,cost=m.c,wall_ns=time.perf_counter_ns()-start)
    except Limit:return dict(status="deferred",count=None,tuples=None,work=m.work,cost=m.c,wall_ns=time.perf_counter_ns()-start)

def panel(seed,reps,shift=False):
    rng=random.Random(seed)
    for family in FAMILIES:
        for reg in REGIMES:
            for i in range(reps):
                n=rng.choice((8,12,16)if not shift else(20,24,28));yield family,reg,n,fixture(rng,family,reg,n,shift)

def fit():
    totals={f:defaultdict(int)for f in FAMILIES}
    for fam,reg,n,s in panel(2027010273,1):
        q=Query(s.context,s.version,"count")
        for order in permutations(range(len(s.domains))):
            r=run_method(s,q,fam,"multiway",CAPS[-1],order)
            assert r["count"]is not None;totals[fam][order]+=r["work"]
    return {f:min(t,key=lambda o:(t[o],o))for f,t in totals.items()}

def run():
    fixed=fit();rows=[]
    for name,seed,reps,shift in (("held",2027010274,2,False),("shift",2027010275,1,True)):
        for i,(fam,reg,n,s)in enumerate(panel(seed,reps,shift)):
            expected=oracle(s)
            for purpose in ("count","all"):
                q=Query(s.context,s.version,purpose)
                methods=[("natural","multiway","natural"),("reverse","multiway","reverse"),("degree","multiway","degree"),("fit_fixed","multiway",fixed[fam]),("binary","binary",None),("binary_semijoin","binary_semijoin",None)]
                if purpose=="count":methods.append(("factor_count","factor_count",None))
                if purpose=="count"and fam.startswith("path"):methods.append(("tree_count","tree_count",None))
                for j,cap in enumerate(CAPS):
                    k=(i+j)%len(methods)
                    for tag,method,order in methods[k:]+methods[:k]:
                        r=run_method(s,q,fam,method,cap,order)
                        assert r["work"]<=cap
                        if r["status"]=="exact_finite_observed":
                            assert r["count"]==len(expected)
                            if purpose=="all":assert len(r["tuples"])==len(set(r["tuples"])) and set(r["tuples"])==set(expected)
                        else:assert r["count"]is None and r["tuples"]is None
                        r.pop("tuples");rows.append(dict(panel=name,world=i,family=fam,regime=reg,n=n,domains=s.domains,expected=len(expected),purpose=purpose,cap=cap,method=tag,**r))
    stale=run_method(s,Query("wrong",s.version,"count"),fam,"multiway",CAPS[-1],"natural");assert stale["status"]=="refused"
    return dict(fit_fixed=fixed,rows=rows,stale=stale)

if __name__=="__main__":
    r=run();Path("result.json").write_text(json.dumps(r,indent=2));print(r["fit_fixed"],len(r["rows"]))
