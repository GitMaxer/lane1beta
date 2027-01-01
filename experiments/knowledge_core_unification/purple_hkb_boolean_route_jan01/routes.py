"""Preregister typed Boolean masks; a 22-bit route, not a learned label.

Whole route is 0. Single axis uses j=7 sentinel. Pair mask is canonical
(binary assignment of Cartesian category pairs, bit0 side0). No data needed.
"""
from itertools import combinations
import numpy as np
from ..purple_hkb_patch_bank_jan01.bank import ALL,SHAPE
from ..purple_hkb_packed_domains_jan01.domains import slot,slots
from ..purple_hkb_adaptive_split_jan01.fixture import CANDIDATES as SINGLE
NONE=7;WHOLE=0;AXES=(2,3,4,5)
def code(k,j,mask):return int(k|(j<<3)|(mask<<6))
def decode(r):return (r&7,(r>>3)&7,r>>6)
def valid_route(r):
    if type(r)is not int or not 0<r<2**22:return False
    k,j,m=decode(r)
    if k not in range(6)or j not in (*range(6),NONE)or k==j:return False
    n=SHAPE[k]if j==NONE else SHAPE[k]*SHAPE[j]
    return bool(m&1 and 0<m<(1<<n)-1)
def arity(r):return 0 if r==0 else 1 if decode(r)[1]==NONE else 2
def canonical(mask,n):
    return int(mask if mask&1 else mask^((1<<n)-1))
def pair(k,j,fn):
    n=SHAPE[k]*SHAPE[j];m=sum(1<<(a*SHAPE[j]+b)for a in range(SHAPE[k])for b in range(SHAPE[j])if fn(a,b))
    return code(k,j,canonical(m,n))
def side(cell,r):
    if r==WHOLE:return 0
    k,j,m=decode(r);p=cell[k] if j==NONE else cell[k]*SHAPE[j]+cell[j]
    return int(not(m>>p&1))
def mask_for(x,i,r=WHOLE,v=0):
    a=slots(x)==i
    if r==WHOLE:return a if v==0 else np.zeros(len(x),dtype=bool)
    k,j,m=decode(r);p=x[:,k]if j==NONE else x[:,k]*SHAPE[j]+x[:,j]
    return a&(((m>>p)&1)==(1-v))
def all_cells(i,r=WHOLE,v=0):return ALL[mask_for(ALL,i,r,v)]
def domain_levels(i,r,v):
    x=all_cells(i,r,v);return tuple(set(map(int,np.unique(x[:,k])))for k in range(len(SHAPE)))
def support_report(x,i,r,v):
    marginal=bool(len(x)and all(set(map(int,np.unique(x[:,k])))==a for k,a in enumerate(domain_levels(i,r,v))))
    missing=[]
    if arity(r)==2:
        k,j,_=decode(r);allowed={(int(z[k]),int(z[j]))for z in all_cells(i,r,v)}
        seen={(int(z[k]),int(z[j]))for z in x};missing=sorted(allowed-seen)
        joint=seen==allowed
    else:joint=True
    return dict(marginals=marginal,joint=joint,missing_joint_pairs=missing,full=marginal and joint)
def full_support(x,i,r,v):return support_report(x,i,r,v)["full"]
SINGLE_CODES=tuple(code(k,NONE,m)for k,m in SINGLE)
def memberships(n):return (1,)if n==2 else (3,5,9)
relations={}
for k,j in combinations(AXES,2):
    nk,nj=SHAPE[k],SHAPE[j]
    for a in memberships(nk):
        for b in memberships(nj):
            for name,fn in (("xor",lambda x,y:x!=y),("and",lambda x,y:x and y),("or",lambda x,y:x or y)):
                r=pair(k,j,lambda x,y:fn(bool(a>>x&1),bool(b>>y&1)))
                relations.setdefault(r,(k,j,name,a,b))
    if nk==nj:relations.setdefault(pair(k,j,lambda x,y:x==y),(k,j,"equal",0,0))
PAIR_CODES=tuple(sorted(relations))
CANDIDATES=SINGLE_CODES+PAIR_CODES
# Four fixed examples of high-order structures, separate from model inputs.
HIDDEN=(
    pair(2,5,lambda a,b:(a%2)==b),
    pair(3,5,lambda a,b:(a in (0,3)) and b==0),
    pair(2,4,lambda a,b:a==b),
    pair(3,4,lambda a,b:(a in (0,2))!=(b in (0,3))),
    code(2,4,0x5A3D), # arbitrary pair lookup outside prereg Boolean family
)
assert all(r in PAIR_CODES for r in HIDDEN[:4]) and HIDDEN[4]not in PAIR_CODES
