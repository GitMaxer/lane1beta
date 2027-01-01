"""Exact image modulo 2**k of the integer signed Walsh residual design.
Generator elimination in packed per-coordinate bitplanes, no source values,
floating-point solver, dense basis, or retained alternative coordinates.
"""
import numpy as np
from time import perf_counter_ns
from ..hkb.contract import require
from ..purple_integer_residual_jan01.decoder import Layout
from ..purple_direct_transport_jan01.bitset import row_masks,lin,array,REVERSE
from ..purple_geometric_bitplanes_jan01.bitpack import pack,unpack,MAX
MAGIC=b'W2A'
PLANES=(1,2,3,4,6,8)
def adds(a,b,mask):
    carry=0;out=[]
    for x,y in zip(a,b,strict=True):
        t=x^y;out.append(t^carry);carry=(x&y)|(t&carry)
    return tuple(out)
def subs(a,b,mask):
    borrow=0;out=[]
    for x,y in zip(a,b,strict=True):
        t=x^y;out.append(t^borrow);borrow=((mask^x)&y)|((mask^t)&borrow)
    return tuple(out)
def generators(l,k):
    require(type(l)is Layout and l.width in(256,512)and type(k)is int and 1<=k<=8 and 0<l.r<=l.width and len(l.keys)==len(l.columns)and len(l.sign_bits)==len(l.keys)*l.width//8,'bounded exact layout')
    w=l.width;rows=row_masks(w);out=[];nb=w//8
    for i,c in enumerate(l.columns):
        require(type(c)is bytes and len(c)%6==0,'exact column triples')
        sg=int.from_bytes(l.sign_bits[i*nb:(i+1)*nb].translate(REVERSE),'little')
        for a,b,d in np.frombuffer(c,'<u2').reshape(-1,3):
            for x in (a,b):
                u=lin(int(x),rows);dif=lin(int(x^d),rows);neg=dif&(u^sg)
                out.append((dif,)+(neg,)*(k-1))
    require(len(out)==l.r,'exact residual column count');return out
def step(gens,mask):
    p=[];deps=[];piv={};k=len(gens[0])
    for g in gens:
        v=g[0];co=0
        while v:
            h=v.bit_length()-1
            if h in piv:
                a,b=piv[h];v^=a;co^=b
            else:
                i=len(p);p.append(g);piv[h]=(v,co^(1<<i));break
        if not v:deps.append((g,co))
    require(len(p)+len(deps)==len(gens),'complete deterministic parity elimination')
    nxt=[]
    if k>1:
        nxt=[g[:-1]for g in p]
        for g,co in deps:
            while co:
                bit=co&-co;g=subs(g,p[bit.bit_length()-1],mask);co^=bit
            require(g[0]==0,'exact divisible generated residual')
            nxt.append(g[1:])
    return tuple(p),piv,nxt
def solve(piv,v):
    co=0
    while v:
        h=v.bit_length()-1;require(h in piv,'outside exact modular image');a,b=piv[h];v^=a;co^=b
    return co
def selected(p,co,k,mask):
    out=(0,)*k
    while co:
        bit=co&-co;out=adds(out,p[bit.bit_length()-1],mask);co^=bit
    return out
def planes(z,k):
    return tuple(int.from_bytes(np.packbits(((z>>i)&1).astype(np.uint8),bitorder='little').tobytes(),'little')for i in range(k))
def image_encode(l,y,k=8):
    require(type(y)is np.ndarray and y.dtype==np.int64 and y.shape==(l.width,)and np.all(y%2==0)and np.all(y>=-MAX//2)and np.all(y<=MAX//2),'exact even bounded spectrum')
    mask=(1<<l.width)-1;g=generators(l,k);target=planes(y//2,k);result={};bits=0;offset=0;ranks=[]
    for i in range(k):
        p,piv,g=step(g,mask);ranks.append(len(p));co=solve(piv,target[0]);bits|=co<<offset;offset+=len(p)
        target=subs(target,selected(p,co,k-i,mask),mask);require(target[0]==0,'exact target parity');target=target[1:]
        if i+1 in PLANES:result[i+1]=(bits.to_bytes((offset+7)//8,'little'),tuple(ranks))
    return result
def image_decode(l,k,descriptor):
    mask=(1<<l.width)-1;g=generators(l,k);require(type(descriptor)is bytes and len(descriptor)<=(l.r*k+7)//8,'bounded image descriptor');bits=int.from_bytes(descriptor,'little');offset=0;out=(0,)*k;ranks=[]
    for i in range(k):
        p,piv,g=step(g,mask);r=len(p);ranks.append(r);co=(bits>>offset)&((1<<r)-1);offset+=r
        out=adds(out,(0,)*i+selected(p,co,k-i,mask),mask)
    require(len(descriptor)==(offset+7)//8 and bits>>offset==0,'exact image descriptor length and padding')
    z=np.zeros(l.width,dtype=np.int64)
    for i,v in enumerate(out):z+=array(v,l.width).astype(np.int64)<<i
    return z,tuple(ranks)
def work_bound(l,k):
    # Conservative Python transient charge: three generator lists + pivot
    # descriptors and dependent tuples + bitplane temporaries. No retained cache.
    return (3*l.r*k+12*l.r+64*k+64)*128+16*l.width+65536
def candidates(l,y):
    start=perf_counter_ns();desc=image_encode(l,y,max(PLANES));basis_ms=(perf_counter_ns()-start)/1e6
    out={};meta={}
    for k,(b,r) in desc.items():
        t=perf_counter_ns();div=1<<(k+1);q=y//div;p=MAGIC+bytes([k])+len(b).to_bytes(2,'little')+b+pack(q)
        out[k]=p;meta[k]=dict(ranks=r,descriptor_bytes=len(b),packet_bytes=len(p),basis_ms=basis_ms,quotient_ms=(perf_counter_ns()-t)/1e6,modeled_workspace_bytes=work_bound(l,k))
    return out,meta
def decode(l,p):
    require(type(p)is bytes and 6<len(p)<=131072 and p[:3]==MAGIC and p[3]in PLANES,'exact modular image transport header');k=p[3];n=int.from_bytes(p[4:6],'little');require(n<=(l.r*k+7)//8 and 6+n<len(p),'bounded image descriptor header')
    z,r=image_decode(l,k,p[6:6+n]);q=unpack(p[6+n:]);div=1<<(k+1)
    require(q.shape==(l.width,)and np.all(q>=-(MAX//2//div))and np.all(q<=MAX//2//div),'bounded quotient spectrum')
    y=q*div+2*z;require(np.all(y>=-MAX//2)and np.all(y<=MAX//2),'exact reconstructed spectrum range');return y
