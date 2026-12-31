"""Overlapping learned cliques with exact conditional contractions.

Each factor is a conditional count probability from the *same* witnessed
joint cohort, not an independent authority. Separator subtraction prevents
counting shared evidence twice. Structure is qualified on independent CAL.
This candidate uses a bounded greedy running-intersection forest: no claim of
optimal unrestricted graph learning.
"""
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import math,weakref
import numpy as np
from ..hkb.contract import encode,require
from ..global_merge.experience_core import ExperienceCore
from ..blue_wave17_hypergraph.hypergraph import observations,_validate_disjoint,_cohort,_counts,_ll,learn_partition

_ISSUED={}
@dataclass(frozen=True)
class Factor:
    axes:tuple
    separator:tuple
    counts:tuple
    @property
    def new(self):return tuple(i for i in self.axes if i not in self.separator)
    @property
    def parameters(self):return 3**len(self.axes)-3**len(self.separator)
    def conditional(self,alpha):
        x=np.asarray(self.counts,float).reshape((3,)*len(self.axes));p=(x+alpha/x.size)/(x.sum()+alpha)
        axis=tuple(j for j,k in enumerate(self.axes) if k in self.new)
        return p/p.sum(axis=axis,keepdims=True)

@dataclass(frozen=True)
class Model:
    owner:str
    facets:tuple
    location:tuple
    factors:tuple
    source_digest:str
    cohort_digest:str
    alpha:float
    fit_rows:int
    cal_rows:int
    method:str
    execution_permitted:bool=False
    def digest(self):return sha256(encode(dict(owner=self.owner,facets=self.facets,location=self.location,factors=[(f.axes,f.separator,f.counts) for f in self.factors],source=self.source_digest,cohort=self.cohort_digest,alpha=self.alpha,fit=self.fit_rows,cal=self.cal_rows,method=self.method,execution=self.execution_permitted))).hexdigest()
    @property
    def parameters(self):return sum(f.parameters for f in self.factors)
    @property
    def theta(self):return sha256(encode([(f.axes,f.separator) for f in self.factors])).hexdigest()
    def current(self,owner):
        row=_ISSUED.get(id(self));return type(owner) is ExperienceCore and row is not None and row[0]() is self and row[1]==self.digest() and self.owner==owner.digest()

def _seal(model):
    i=id(model);_ISSUED[i]=(weakref.ref(model,lambda _,i=i:_ISSUED.pop(i,None)),model.digest());return model

def _validate(structure,d):
    seen=set();cliques=[]
    for axes,sep in structure:
        require(tuple(sorted(set(axes)))==axes and tuple(sorted(set(sep)))==sep and bool(set(axes)-set(sep)),"strict factor axes")
        require(set(axes)&seen==set(sep),"separator not running intersection")
        require(not sep or any(set(sep)<=set(a) for a in cliques),"separator not in a previous clique")
        seen.update(axes);cliques.append(axes)
    require(seen==set(range(d)),"factor cover")


def structure(x,k=3):
    """FIT-only multi-start greedy ordered clique growth. A higher-order initial
    clique can discover parity invisible to pairs; new cliques may overlap a
    previous clique. Every new variable has exactly one conditional factor.
    """
    d=x.shape[1];require(type(k) is int and 1<=k<=min(d,4),"bounded cliques")
    n=len(x);cache={}
    def sc(a):
        if a not in cache:cache[a]=_ll(_counts(x,a))-.5*(3**len(a)-1)*math.log(n) if a else 0.
        return cache[a]
    roots=[a for width in range(1,k+1) for a in combinations(range(d),width)]
    best=None
    for root in roots:
        current=[(root,())];seen=set(root);total=sc(root)
        while len(seen)<d:
            remaining=tuple(sorted(set(range(d))-seen));seps={()}
            for old,_ in current:
                for width in range(1,min(k-1,len(old))+1):seps.update(combinations(old,width))
            candidates=[]
            for sep in sorted(seps):
                for width in range(1,min(k-len(sep),len(remaining))+1):
                    for new in combinations(remaining,width):
                        axes=tuple(sorted((*sep,*new)));v=sc(axes)-sc(sep)
                        gain=v-sum(sc((i,)) for i in new)
                        candidates.append((gain,v,axes,sep,new))
            # Always allow independent singletons, exact fit-score comparison.
            gain,v,axes,sep,new=max(candidates,key=lambda row:(row[0],-len(row[2]),tuple(-i for i in row[2]),tuple(-i for i in row[3])))
            current.append((axes,sep));seen.update(new);total+=v
        cand=(total,tuple(current))
        if best is None or cand[0]>best[0]+1e-10 or abs(cand[0]-best[0])<=1e-10 and cand[1]<best[1]:best=cand
    result=best[1];_validate(result,d);return result

def _factors(rows,st):return tuple(Factor(a,s,tuple(map(int,_counts(rows,a)))) for a,s in st)
def _logprob(factors,rows,alpha):
    z=np.zeros(len(rows))
    for f in factors:z+=np.log(f.conditional(alpha)[tuple(rows[:,f.axes].T)])
    return z

def fit(owner,fq,cq,facets,*,alpha=1.,max_clique=3,cal_slack=0.,exact=False):
    require(type(alpha) in (float,int) and math.isfinite(alpha) and 0<alpha<=100,"smoothing")
    require(type(cal_slack) in (float,int) and math.isfinite(cal_slack) and 0<=cal_slack<=.05,"declared CAL score budget")
    require(type(max_clique) is int and 1<=max_clique<=min(len(facets),4),"clique cap")
    generation=owner.digest();f=observations(owner,fq,facets,'fit');c=observations(owner,cq,facets,'validate');_validate_disjoint(f,c)
    require(len(f)>=24 and len(c)>=24 and owner.digest()==generation,"source minimum/current")
    x=np.array([r.labels for r in f]);y=np.array([r.labels for r in c]);d=x.shape[1]
    choices={'independent':tuple(((i,),()) for i in range(d)), 'disjoint':tuple((b,()) for b in learn_partition(x,max_clique)), 'junction':structure(x,max_clique), 'dense':((tuple(range(d)),()),)}
    
    if exact:
        st,search=exact_structure(x,max_clique);choices['junction_exact']=st
    else:search=None
    tables={k:_factors(x,v) for k,v in choices.items()};ps={k:_logprob(v,y,alpha) for k,v in tables.items()};base=ps['independent'];panels={}
    for k,v in tables.items():
        gain=ps[k]-base;panels[k]=dict(nll=float(-ps[k].mean()),gain=float(gain.mean()),lower=float(gain.mean()-1.96*gain.std(ddof=1)/math.sqrt(len(y))),parameters=sum(f.parameters for f in v),structure=choices[k])
    if search is not None:panels['junction_exact']['search']=search
    valid=[k for k in choices if k=='independent' or panels[k]['lower']>0];best=max(valid,key=lambda k:float(ps[k].mean()));admitted=[]
    for k in valid:
        delta=ps[best]-ps[k];bound=1.96*float(delta.std(ddof=1))/math.sqrt(len(y))
        if float(delta.mean())<=bound+cal_slack+1e-12:admitted.append(k)
    selected=min(admitted,key=lambda k:(panels[k]['parameters'],panels[k]['nll'],k))
    source=sha256(encode([(r.entity,r.pins) for r in (*f,*c)])).hexdigest();cohort=_cohort(f,c)
    models={k:_seal(Model(generation,facets,f[0].location,v,source,cohort,float(alpha),len(f),len(c),k)) for k,v in tables.items()};require(owner.digest()==generation,'owner changed')
    return models[selected],models,panels


def _product(items):
    axes=tuple(sorted(set(i for a,_ in items for i in a)));out=np.ones((3,)*len(axes))
    for a,v in items:out*=v.reshape(tuple(3 if i in a else 1 for i in axes))
    return axes,out


def infer(owner,model,cue,targets,*,location):
    """Exact variable elimination on disjoint/overlapping factors. Unknown
    source support refuses when a factor's actually observed partial stratum
    is absent. This is inference, not factual lookup or write authority.
    """
    if type(model) is not Model or not model.current(owner):return 'stale',None,None
    if location!=model.location:return 'wrong_scope',None,None
    require(type(cue) is dict and all(type(i) is int and i in model.facets and type(v) is int and 0<=v<3 for i,v in cue.items()),'strict cue')
    require(type(targets) is tuple and len(targets)>0 and len(set(targets))==len(targets) and all(type(i) is int and i in model.facets and i not in cue for i in targets),'strict targets')
    c={model.facets.index(i):v for i,v in cue.items()};t=tuple(model.facets.index(i) for i in targets);factors=[];peak=1
    for f in model.factors:
        sel=tuple(c.get(i,slice(None)) for i in f.axes)
        if np.asarray(f.counts).reshape((3,)*len(f.axes))[sel].sum()==0:return 'unobserved_cue_stratum',None,None
        a=tuple(i for i in f.axes if i not in c);full=f.conditional(model.alpha);v=full[sel];peak=max(peak,full.size,v.size);factors.append((a,v))
    remaining=set(range(len(model.facets)))-set(c)-set(t)
    while remaining:
        # Deterministic minimum induced width, no held outcome.
        i=min(remaining,key=lambda i:(len(set(j for a,_ in factors if i in a for j in a)),i));remaining.remove(i)
        linked=[f for f in factors if i in f[0]];factors=[f for f in factors if i not in f[0]]
        axes,v=_product(linked);peak=max(peak,v.size);index=axes.index(i);factors.append((tuple(j for j in axes if j!=i),v.sum(axis=index)))
    axes,v=_product(factors);peak=max(peak,v.size);require(set(axes)==set(t) and v.sum()>0,'invalid contraction');v=v.transpose(tuple(axes.index(i) for i in t));v=v/v.sum()
    require(model.current(owner),'owner changed during inference')
    return 'inferred_candidate_only',v,dict(peak_tensor_cells=int(peak),factor_numeric_bytes=sum(len(f.counts)*8 for f in model.factors))

def exact_structure(x,k=3,*,max_states=200000):
    """FIT-only dynamic programming over bounded running-intersection states.

    Future admissible attachments depend on the seen vertices and all allowed
    separator subsets, not the historical order. Memoization merges equivalent
    states. Refuse when the state cap is reached; never claim exact beyond cap.
    """
    from functools import lru_cache
    d=x.shape[1];require(type(k) is int and 1<=k<=min(d,3) and d<=6,'bounded exact graph search')
    require(type(max_states) is int and 1<=max_states<=1000000,'bounded graph states');n=len(x);cache={};visited=0
    def subset(mask):return tuple(i for i in range(d) if mask>>i&1)
    def mask(items):return sum(1<<i for i in items)
    def score(a):
        if a not in cache:cache[a]=_ll(_counts(x,subset(a)))-.5*(3**a.bit_count()-1)*math.log(n) if a else 0.
        return cache[a]
    allmask=(1<<d)-1
    pairs=tuple(mask(a) for a in combinations(range(d),2));pair_index={a:i for i,a in enumerate(pairs)}
    def more(axes):return sum(1<<pair_index[p] for p in (mask(z)for z in combinations(subset(axes),2)))
    @lru_cache(None)
    def solve(seen,pairbits):
        nonlocal visited;visited+=1
        require(visited<=max_states,'exact graph state cap')
        if seen==allmask:return 0.,()
        remain=subset(allmask^seen);seps=[0]+[1<<i for i in subset(seen)]
        if k>=3:seps.extend(p for i,p in enumerate(pairs) if pairbits>>i&1)
        best=None
        for s in seps:
            for width in range(1,min(k-s.bit_count(),len(remain))+1):
                for new in combinations(remain,width):
                    add=mask(new);a=s|add;future,st=solve(seen|add,pairbits|more(a));value=score(a)-score(s)+future;path=((subset(a),subset(s)),)+st
                    if best is None or value>best[0]+1e-10 or abs(value-best[0])<=1e-10 and path<best[1]:best=value,path
        return best
    objective,result=solve(0,0);_validate(result,d);return result,dict(objective=objective,states=visited,exact=True)
