"""Bounded clique-tree transport LP for graph costs with cycles.
Exact on a validated tree decomposition, otherwise explicitly local relaxation.
"""
from dataclasses import dataclass
from itertools import product,combinations
from math import fsum
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from experiments.knowledge_core_unification.hkb.contract import INDEX,require
from experiments.knowledge_core_unification.global_merge.experience_core import ExperienceCore
from ..y251.bounds import _simplex
from ..y264.forest import validate,_interval

def decompose(n,edges,F=(),cap=4):
    graph=[set() for _ in range(n)]
    for i,j in tuple((e[0],e[1]) for e in edges)+tuple(combinations(F,2)):
        graph[i].add(j);graph[j].add(i)
    active=set(range(n));bags=[];eliminated=[]
    while active:
        def score(v):
            nbr=sorted(graph[v]&active)
            return sum(j not in graph[i] for i,j in combinations(nbr,2)),len(nbr),v
        v=min(active,key=score);nbr=sorted(graph[v]&active)
        if len(nbr)+1>cap:return None
        bags.append(tuple(sorted([v,*nbr])));eliminated.append(v)
        for i,j in combinations(nbr,2):graph[i].add(j);graph[j].add(i)
        active.remove(v)
    order={v:i for i,v in enumerate(eliminated)};links=[]
    for i,b in enumerate(bags):
        later=[order[v] for v in b if order[v]>i]
        if later:links.append((i,min(later)))
    # Running intersection: bags containing each variable form a connected subtree.
    adj=[set() for _ in bags]
    for i,j in links:adj[i].add(j);adj[j].add(i)
    for var in range(n):
        S={i for i,b in enumerate(bags) if var in b};seen=set();todo=[next(iter(S))]
        while todo:
            u=todo.pop()
            if u in seen:continue
            seen.add(u);todo.extend((adj[u]&S)-seen)
        if seen!=S:raise RuntimeError('invalid tree decomposition')
    return tuple(bags),tuple(links)

def solve(p,edges,unary,F,bags,links):
    states=[np.array(tuple(product(range(3),repeat=len(b))),int) for b in bags]
    offsets=np.cumsum([0]+[len(s) for s in states]);dim=int(offsets[-1])
    rr=[];cc=[];vv=[];rhs=[];normrows=[]
    def add(parts,b):
        row=len(rhs)
        for i,mask,sign in parts:
            idx=np.flatnonzero(mask)+offsets[i]
            rr.extend([row]*len(idx));cc.extend(map(int,idx));vv.extend([sign]*len(idx))
        rhs.append(float(b))
    def loc(vars):return next(i for i,b in enumerate(bags) if set(vars)<=set(b))
    for i,s in enumerate(states):
        normrows.append(len(rhs));add(((i,np.ones(len(s),bool),1.),),1.)
    for v,q in enumerate(p):
        i=loc((v,));h=bags[i].index(v)
        for x in range(3):add(((i,states[i][:,h]==x,1.),),q[x])
    for i,j in links:
        common=tuple(sorted(set(bags[i])&set(bags[j])))
        a=[bags[i].index(k) for k in common];b=[bags[j].index(k) for k in common]
        for x in product(range(3),repeat=len(common)):
            add(((i,np.all(states[i][:,a]==x,axis=1),1.),(j,np.all(states[j][:,b]==x,axis=1),-1.)),0.)
    if len(F)>=2:
        i=loc(F);a=[bags[i].index(k) for k in F]
        for x in product(range(3),repeat=len(F)):
            add(((i,np.all(states[i][:,a]==x,axis=1),1.),),prod_prob(p,F,x))
    A=coo_matrix((vv,(rr,cc)),shape=(len(rhs),dim)).tocsr();b=np.array(rhs);cost=np.zeros(dim)
    for u,v,c in edges:
        i=loc((u,v));s=states[i];h=bags[i].index(u);k=bags[i].index(v)
        cost[offsets[i]:offsets[i+1]]+=c.reshape(3,3)[s[:,h],s[:,k]]
    for v,c in unary:
        i=loc((v,));cost[offsets[i]:offsets[i+1]]+=c[states[i][:,bags[i].index(v)]]
    def bound(c):
        r=linprog(c,A_eq=A,b_eq=b,bounds=(0,None),method='highs')
        if not r.success:return None
        x=np.array(r.x);y=np.array(r.eqlin.marginals)
        if not np.isfinite(x).all() or not np.isfinite(y).all() or x.min()<-1e-9 or np.max(abs(A@x-b))>1e-8:return None
        violation=A.T@y-c
        for i,row in enumerate(normrows):y[row]-=max(0.,float(np.max(violation[offsets[i]:offsets[i+1]])))+1e-12
        if np.max(A.T@y-c)>1e-10:return None
        d=float(b@y)-1e-12;primal=float(c@x)
        if abs(primal-d)>1e-7:return None
        return d,primal
    l=bound(cost);h=bound(-cost)
    if l is None or h is None:return None
    return (l[0],-h[0],max(l[1]-l[0],h[1]-h[0]),dim)

def prod_prob(p,F,x):return float(np.prod([p[i][j] for i,j in zip(F,x,strict=True)]))

@dataclass(frozen=True)
class Junction:
    interval:tuple
    exact:bool
    mode:str
    max_bag:int
    cells:int
    gap:float

def _branch(p,e,u,forest,F):
    soft={i for i,x in enumerate(p) if np.count_nonzero(x>1e-12)>1};F=tuple(i for i in F if i in soft)
    lo,hi,exact=_interval(p,e,u,forest,F)
    if exact:return Junction((lo,hi),True,'local_exact',1 if not e else 2,0,0.)
    tree=decompose(len(p),e,F)
    if tree is None:return Junction((lo,hi),False,'width_relaxation',0,0,0.)
    bags,links=tree
    x=solve(p,e,u,F,bags,links)
    if x is None:return Junction((lo,hi),False,'numeric_relaxation',max(map(len,bags)),0,0.)
    a,b,gap,cells=x
    # Intersect two independently valid enclosures, avoid any inverted numerics.
    a=max(a,lo-1e-12);b=min(b,hi+1e-12)
    if a>b+1e-8:return Junction((lo,hi),False,'numeric_relaxation',max(map(len,bags)),cells,gap)
    return Junction((min(a,b),b),True,'junction_exact',max(map(len,bags)),cells,gap)

def interval(marginals,edges,unary=(),factorized=()):
    if type(marginals) is not tuple or type(factorized) is not tuple or len(set(factorized))!=len(factorized) or any(type(i) is not int or not 0<=i<len(marginals) for i in factorized):raise ValueError('qualified subset')
    p=tuple(_simplex(v) for v in marginals);e,u,forest=validate(len(p),edges,unary)
    return _branch(p,e,u,forest,factorized)

@dataclass(frozen=True)
class Result:
    status:str
    generation:str
    packet_sha:str
    interval:tuple|None
    exact:bool
    branches:tuple
    execution_permitted:bool=False

def read_junction(core,packet,view64,program,path,labels,edges,unary=(),**options):
    if type(core) is not ExperienceCore or type(labels) is not tuple or not 1<=len(labels)<=64 or len(set(labels))!=len(labels) or any(k not in INDEX for k in labels):raise ValueError('explicit owner and bounded facets')
    e,u,forest=validate(len(labels),edges,unary)
    gen=core.digest();j=core.read_alternatives(packet,view64,program,path,**options);sha=j.source.frame.packet_sha
    def refusal(s):return Result(s,gen,sha,None,False,())
    if gen!=j.source.generation or gen!=core.digest() or not program.current():return refusal('stale')
    if j.status!='inferred_alternatives' or not j.source.frame.branches:return refusal(j.status)
    factors=dict(j.factorized);rows=[]
    for b in j.source.frame.branches:
        d=dict(b.components)
        if any(k not in d for k in labels):return refusal('missing_facet')
        p=tuple(_simplex(d[k]) for k in labels)
        F=tuple(i for i,k in enumerate(labels) if b.dependence=='independent' and k in factors.get(b.identity,()))
        rows.append((b.mass,_branch(p,e,u,forest,F)))
    require(abs(fsum(r[0] for r in rows)-1.)<=1e-12,'branch mass')
    value=(fsum(m*r.interval[0] for m,r in rows),fsum(m*r.interval[1] for m,r in rows));exact=all(r.exact for _,r in rows)
    if gen!=core.digest() or not program.current():return refusal('stale')
    return Result('sharp_junction_candidate' if exact else 'safe_local_relaxation',gen,sha,value,exact,tuple(r for _,r in rows))
