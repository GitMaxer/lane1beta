"""Finite source-qualified relation composition over an explicitly supplied path."""
from dataclasses import dataclass
from types import MappingProxyType
from collections import defaultdict
import hashlib,json
import numpy as np

def orbit(a,b,inv):
    return min((a,b),(inv[b],inv[a]))

@dataclass(frozen=True)
class Witness:
    sid:str
    triples:tuple
    def __post_init__(self):
        if not isinstance(self.sid,str) or not self.sid or not isinstance(self.triples,tuple):
            raise ValueError("immutable explicit source")
        if any(not isinstance(t,tuple) or len(t)!=3 or any(type(i)!=int for i in t) for t in self.triples):
            raise ValueError("explicit integer triples")
@dataclass(frozen=True)
class Ledger:
    witnesses:tuple
    inverse:tuple
    digest:str
    support:object
    conflicts:object
    lineage:object

def ledger(witnesses,inv):
    inv=tuple(inv);R=len(inv)
    if not R or sorted(inv)!=list(range(R)) or any(inv[inv[i]]!=i for i in range(R)):
        raise ValueError("involutive typed inverse")
    W=tuple(sorted(witnesses,key=lambda w:w.sid))
    if len({w.sid for w in W})!=len(W):raise ValueError("duplicate source ID")
    evidence=defaultdict(lambda:defaultdict(set))
    for w in W:
        for a,b,c in w.triples:
            if min(a,b,c)<0 or max(a,b,c)>=R:raise ValueError("unknown relation ID")
            pair=orbit(a,b,inv);r=(inv[b],inv[a])
            if (a,b)==pair:evidence[pair][c].add(w.sid)
            if r==pair:evidence[pair][inv[c]].add(w.sid)
    support={};conflicts={};lineage={}
    for pair,v in evidence.items():
        lineage[pair]=MappingProxyType({c:frozenset(ids)for c,ids in v.items()})
        if len(v)!=1:
            conflicts[pair]=frozenset(v);continue
        c=next(iter(v));a,b=pair;support[pair]=frozenset((c,))
        support[inv[b],inv[a]]=frozenset((inv[c],))
    h=hashlib.sha256(json.dumps([inv,[(w.sid,w.triples)for w in W]],separators=(',',':')).encode()).hexdigest()
    return Ledger(W,inv,h,MappingProxyType(support),MappingProxyType(conflicts),MappingProxyType(lineage))

def revise(book,remove=(),add=()):
    r=set(remove);old={w.sid:w for w in book.witnesses}
    if not r<=old.keys():raise ValueError("unknown revoked source")
    return ledger([w for w in book.witnesses if w.sid not in r]+list(add),book.inverse)

def remove_orbit(book,pair):
    pair=orbit(*pair,book.inverse)
    return revise(book,remove=set().union(*book.lineage.get(pair,{}).values()))

def changed_orbits(a,b):
    if a.inverse!=b.inverse:raise ValueError("schema changed")
    return frozenset(orbit(*k,a.inverse)for k in a.support.keys()|b.support.keys() if a.support.get(k)!=b.support.get(k))

@dataclass(frozen=True)
class Chart:
    book_digest:str
    supplied_path:tuple
    outcomes:frozenset
    dependencies:frozenset
    counts:tuple
    probabilities:tuple

def chart(path,book,prob=None):
    """Exact support never depends on model. Count and rank only witnessed productive branches."""
    inv=book.inverse;R=len(inv);path=tuple(path)
    if any(type(x)!=int or not 0<=x<R for x in path):raise ValueError("unknown relation type")
    if prob is not None:
        prob=np.asarray(prob,dtype=float)
        if prob.shape!=(R,R,R)or not np.all(np.isfinite(prob))or np.any(prob<0):raise ValueError("invalid ranking weights")
    if not path:return Chart(book.digest,path,frozenset(),frozenset(),(0,)*R,(0.,)*R)
    original=path;reverse=tuple(inv[x]for x in path[::-1]);flipped=reverse<path;self_inverse=reverse==path
    if flipped:path=reverse
    n=len(path);deps=set();C={}
    for i,a in enumerate(path):C[i,i+1]={a:(1,1.)}
    for l in range(2,n+1):
        for i in range(n-l+1):
            j=i+l;d={}
            for k in range(i+1,j):
                for a,(na,pa) in C[i,k].items():
                    for b,(nb,pb) in C[k,j].items():
                        deps.add(orbit(a,b,inv))
                        for c in book.support.get((a,b),()):
                            z=d.get(c,(0,0.));w=1. if prob is None else float(prob[a,b,c])
                            d[c]=(z[0]+na*nb,z[1]+pa*pb*w)
            C[i,j]=d
    support=C[0,n];counts=[0]*R;weights=[0.]*R
    for c,(v,w) in support.items():
        counts[c]=v;weights[c]=w
    # Normalize in canonical orientation and then permute, preserving exact
    # numeric equivariance. A self-inverse path averages its score action.
    if self_inverse:
        weights=[.5*(weights[i]+weights[inv[i]])for i in range(R)]
    total=sum(weights);p=tuple(x/total if total>0 else 0. for x in weights)
    if flipped:
        counts=[counts[i]for i in inv];p=tuple(p[i]for i in inv)
    return Chart(book.digest,original,frozenset(i for i,v in enumerate(counts)if v),frozenset(deps),tuple(counts),p)

@dataclass(frozen=True)
class RankPolicy:
    book_digest:str
    threshold:float|None
def choose(result,policy,book):
    """Exact set stays available; singleton ranking only under current CAL policy."""
    if result.book_digest!=book.digest:raise ValueError("stale chart: reread current witnesses")
    if policy.book_digest!=book.digest or policy.threshold is None or len(result.outcomes)<=1:
        return result.outcomes
    m=max(result.probabilities);top=frozenset(i for i in result.outcomes if result.probabilities[i]==m)
    return top if len(top)==1 and m>=policy.threshold else result.outcomes

@dataclass(frozen=True)
class RevisionReceipt:
    current_support:frozenset
    dependency_stable:bool
    retained_singleton:int|None

def requalify_revision(previous,current,old_book,new_book):
    """No new certainty is inferred from revoked/conflicting support.

    Retain only a previously singleton finite result whose dependency set
    excludes every changed rule orbit. Return current candidates separately
    even when that set is singleton but affected. This is a conservative
    prior-result preservation audit, never broad factual authority.
    """
    if previous.book_digest!=old_book.digest or current.book_digest!=new_book.digest:
        raise ValueError("stale revision chart")
    if previous.supplied_path!=current.supplied_path:
        raise ValueError("different supplied ordered path")
    stable=not bool(previous.dependencies&changed_orbits(old_book,new_book))
    if stable and (previous.outcomes,previous.counts,previous.dependencies)!=(current.outcomes,current.counts,current.dependencies):
        raise ValueError("inconsistent dependency receipt")
    keep=next(iter(current.outcomes))if stable and len(current.outcomes)==1 else None
    return RevisionReceipt(current.outcomes,stable,keep)
