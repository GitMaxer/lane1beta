"""Finite exact Hamming-ball enumeration for a four-factor XOR composite."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from types import MappingProxyType
from bounded_resonator import commitment
def need(ok,msg):
    if not ok: raise ValueError(msg)
def validate(d,books,domains):
    need(type(d)is int and 8<=d<=8192 and len(books)==len(domains)==4,'four finite role domains')
    for b,a in zip(books,domains):
        need(0<len(b)<=256 and 0<len(a)<=len(b) and all(type(v)is int and 0<=v<1<<d for v in b),'binary codebook')
        need(all(type(i)is int and 0<=i<len(b) for i in a)and len(set(a))==len(a),'ordered unique role IDs')
def pairs(books,domains,start):
    return tuple((i,j,books[start][i]^books[start+1][j])for i,j in product(domains[start],domains[start+1]))
def blocks(d,r):
    need(type(r)is int and 0<=r<d and r<=256,'bounded integer damage radius')
    return tuple((i*d//(r+1),(1<<((i+1)*d//(r+1)-i*d//(r+1)))-1)for i in range(r+1))
@dataclass(frozen=True)
class Index:
    dimension:int;radius:int;left:tuple;right:tuple;partitions:tuple;maps:tuple;entries:int
def build(d,books,domains,r,max_entries=2_000_000):
    validate(d,books,domains);p=blocks(d,r);l=pairs(books,domains,0);rr=pairs(books,domains,2)
    need(type(max_entries)is int and len(rr)*len(p)<=max_entries and len(l)<=65536,'index resource cap')
    maps=[]
    for off,mask in p:
        m=defaultdict(list)
        for k,(_,_,v)in enumerate(rr):m[(v>>off)&mask].append(k)
        maps.append(MappingProxyType({k:tuple(v)for k,v in m.items()}))
    return Index(d,r,l,rr,p,tuple(maps),len(rr)*len(p))
def exhaustive(index,q):
    need(type(q)is int and 0<=q<1<<index.dimension,'binary query')
    return tuple((a,b,c,d,dist)for a,b,x in index.left for c,d,y in index.right if (dist:=(q^x^y).bit_count())<=index.radius)
def query(index,q,proof,max_candidates=2_000_000):
    need(type(q)is int and 0<=q<1<<index.dimension and type(max_candidates)is int and max_candidates>=0,'bounded query')
    need(proof is None or(type(proof)is str and len(proof)==64 and all(c in '0123456789abcdef'for c in proof)),'source proof syntax')
    if proof is None:return dict(status='no_source_commitment',candidate=None,matches=None,comparisons=0,lookups=0)
    found=[];work=lookups=0
    for a,b,x in index.left:
        z=q^x;hits=set()
        for (off,mask),m in zip(index.partitions,index.maps):
            lookups+=1;hits.update(m.get((z>>off)&mask,()))
            if work+len(hits)>max_candidates:return dict(status='budget_refused',candidate=None,matches=None,comparisons=work,lookups=lookups)
        for j in sorted(hits):
            c,d,y=index.right[j];work+=1;dist=(z^y).bit_count()
            if dist<=index.radius:found.append((a,b,c,d,dist))
    matches=tuple(found);candidate=None
    if not matches:status='outside_radius'
    elif len(matches)!=1:status='ambiguous'
    elif commitment(matches[0][:4])!=proof:status='foreign_commitment'
    else:status='verified';candidate=matches[0][:4]
    return dict(status=status,candidate=candidate,matches=matches,comparisons=work,lookups=lookups)
