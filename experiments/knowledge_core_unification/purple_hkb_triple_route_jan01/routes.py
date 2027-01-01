"""Typed 1/2/3-axis categorical routes, factorized and arbitrary controls.

Old 1/2 axis codes unchanged. Factorized triple formula <=32 bit. Arbitrary
triple mask <=81 bit, persisted only in a sparse per-parent layout. Both
represent exactly two disjoint leaves; no averaged model or hidden page.
"""
from itertools import combinations,product
import numpy as np
from ..purple_hkb_patch_bank_jan01.bank import ALL,SHAPE
from ..purple_hkb_packed_domains_jan01.domains import slots
from ..purple_hkb_boolean_route_jan01 import routes as old
WHOLE=0;AXES=old.AXES;SINGLE_CODES=old.SINGLE_CODES;PAIR_CODES=old.PAIR_CODES
FACTOR=1<<31;LOOKUP=1<<80;FORMULA_DESC={}
def _mask(axes,fn):
    shape=tuple(SHAPE[k]for k in axes);n=int(np.prod(shape))
    m=0
    for ix,c in enumerate(product(*map(range,shape))):
        if fn(c):m|=1<<ix
    return old.canonical(m,n)
def factor(axes,ms,op):
    k,j,l=axes;a,b,c=ms
    def fn(x):
        z=[bool(m>>v&1)for m,v in zip(ms,x)];n=sum(z)
        return bool(n%2)if op==0 else n==3 if op==1 else n>0 if op==2 else n>=2
    m=_mask(axes,fn)
    return FACTOR|k|(j<<3)|(l<<6)|(a<<9)|(b<<13)|(c<<17)|(op<<21),m
def lookup(axes,mask):
    if len(axes)==2:return old.code(*axes,mask)
    k,j,l=axes;return LOOKUP|k|(j<<3)|(l<<6)|(int(mask)<<9)
def descriptor(r):
    if r==WHOLE:return (),0
    if r&LOOKUP:return (r&7,(r>>3)&7,(r>>6)&7),(r&~LOOKUP)>>9
    if r&FACTOR:
        if r in FORMULA_DESC:return FORMULA_DESC[r]
        axes=(r&7,(r>>3)&7,(r>>6)&7);ms=((r>>9)&15,(r>>13)&15,(r>>17)&15);op=(r>>21)&3
        _,m=factor(axes,ms,op);return axes,m
    k,j,m=old.decode(r);return (k,)if j==old.NONE else(k,j),m
def arity(r):return len(descriptor(r)[0])
def valid_route(r):
    if type(r)is not int or r<=0:return False
    try:
        axes,m=descriptor(r)
        if not len(axes)in (1,2,3)or len(set(axes))!=len(axes)or not all(0<=k<6 for k in axes):return False
        n=int(np.prod([SHAPE[k]for k in axes]))
        if not (m&1 and 0<m<(1<<n)-1):return False
        if r&LOOKUP:return len(axes)==3 and r==lookup(axes,m)
        if r&FACTOR:
            ms=((r>>9)&15,(r>>13)&15,(r>>17)&15);op=(r>>21)&3
            return len(axes)==3 and all(0<z<(1<<SHAPE[k])-1 for k,z in zip(axes,ms))and r==factor(axes,ms,op)[0]
        return old.valid_route(r)
    except (ValueError,TypeError,IndexError):return False
def pair_key(r):return descriptor(r)
def side(cell,r):
    axes,m=descriptor(r)
    if not axes:return 0
    ix=0
    for k in axes:ix=ix*SHAPE[k]+int(cell[k])
    return int(not(m>>ix&1))
def mask_for(x,i,r=WHOLE,v=0):
    a=slots(x)==i;axes,m=descriptor(r)
    if not axes:return a if v==0 else np.zeros(len(x),dtype=bool)
    ix=np.zeros(len(x),dtype=np.int64)
    for k in axes:ix=ix*SHAPE[k]+x[:,k]
    # uint64 all allowed group bits, avoids signed overflow on 64 categories.
    selected=((np.uint64(m)>>ix.astype(np.uint64))&np.uint64(1))==(1-v)
    return a&selected
def all_cells(i,r=WHOLE,v=0):return ALL[mask_for(ALL,i,r,v)]
def domain_levels(i,r,v):
    x=all_cells(i,r,v);return tuple(set(map(int,np.unique(x[:,k])))for k in range(len(SHAPE)))
def support_report(x,i,r,v):
    marginal=bool(len(x)and all(set(map(int,np.unique(x[:,k])))==a for k,a in enumerate(domain_levels(i,r,v))))
    axes,_=descriptor(r);missing=[];joint=True
    if len(axes)>=2:
        allowed={tuple(int(z[k])for k in axes)for z in all_cells(i,r,v)};seen={tuple(int(z[k])for k in axes)for z in x}
        missing=sorted(allowed-seen);joint=seen==allowed
    return dict(marginals=marginal,joint=joint,arity=len(axes),missing_joint_categories=missing,missing_joint_pairs=missing if len(axes)==2 else [],full=marginal and joint)
def full_support(x,i,r,v):return support_report(x,i,r,v)["full"]
# Factorized preregistered candidate formulas; deduplicate same mask.
formulas={}
for axes in combinations(AXES,3):
    for ms in product(*(old.memberships(SHAPE[k])for k in axes)):
        for op in range(4):
            r,m=factor(axes,ms,op);FORMULA_DESC[r]=(axes,m);formulas.setdefault((axes,m),r)
TRIPLE_CODES=tuple(sorted(formulas.values()))
CANDIDATES=SINGLE_CODES+PAIR_CODES+TRIPLE_CODES
HIDDEN=(
    factor((2,3,5),(5,5,1),0)[0],
    factor((2,4,5),(3,9,1),1)[0],
    factor((2,3,4),(5,9,3),0)[0],
    factor((2,4,5),(5,3,1),3)[0],
    lookup((2,3,5),0xA53CC35B),
)
assert all(pair_key(r)in formulas for r in HIDDEN[:4])and pair_key(HIDDEN[4])not in formulas
# Canonicalize factorized hidden descriptors to actual stored candidate.
HIDDEN=tuple(formulas.get(pair_key(r),r)for r in HIDDEN)
def route_bytes(r):
    return int(r).to_bytes(max(1,(int(r).bit_length()+7)//8),"little")
def pack_layout(values):
    out=[]
    for r in values:
        if r==WHOLE:out.append(b"\0")
        else:
            require=valid_route(r)
            if not require:raise ValueError("unqualified layout route")
            b=route_bytes(r);out.append(bytes([len(b)])+b)
    return b"".join(out)
def unpack_layout(raw):
    out=[];pos=0
    for _ in range(8):
        if pos>=len(raw):raise ValueError("partial layout")
        n=raw[pos];pos+=1
        if n==0:out.append(WHOLE);continue
        if n>11 or pos+n>len(raw):raise ValueError("invalid route bytes")
        r=int.from_bytes(raw[pos:pos+n],"little");pos+=n
        if not valid_route(r)or len(route_bytes(r))!=n:raise ValueError("noncanonical route")
        out.append(r)
    if pos!=len(raw):raise ValueError("extra layout bytes")
    return tuple(out)
