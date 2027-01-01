"""Exact geometric low spectrum bitplanes from current signed Walsh layout.
Encoder derives residue descriptors from y alone, not source fields/x.
"""
import numpy as np
from ..hkb.contract import require
from ..purple_integer_residual_jan01.decoder import Layout
from .bitpack import pack,unpack,MAX
MAGIC=b'WG1'
def rowbits(w):
    m=w.bit_length()-1;require(w in(256,512),'canonical Walsh width');return ((np.arange(w,dtype=np.uint16)[:,None]>>np.arange(m,dtype=np.uint16)[None,:])&1).astype(np.uint8)
def basis(l):
    require(type(l)is Layout and l.width in(256,512)and 0<len(l.keys)<=16 and len(l.sign_bits)==len(l.keys)*l.width//8,'canonical signed Walsh layout')
    b=rowbits(l.width);m=b.shape[1];s=np.unpackbits(np.frombuffer(l.sign_bits,np.uint8),bitorder='big').reshape(len(l.keys),l.width)
    # degree<=2 polynomial (no constant), plus each known slot sign
    # multiplied by a linear parity. Deterministic coefficient ordering.
    cols=[b[:,j]for j in range(m)];cols.extend(b[:,i]&b[:,j]for i in range(m)for j in range(i+1,m));cols.extend(s[k]&b[:,j]for k in range(len(s))for j in range(m));return np.stack(cols,axis=1)
def as_int(v):return int.from_bytes(np.packbits(v,bitorder='little').tobytes(),'little')
def linear(mask,w):
    b=rowbits(w);m=b.shape[1];require(type(mask)is int and 0<=mask<1<<m,'bounded linear parity descriptor');z=np.array([(mask>>j)&1 for j in range(m)],dtype=np.uint8);return (b@z)&1
def second_coeff(l,target):
    B=basis(l);require(type(target)is np.ndarray and target.dtype==np.uint8 and target.shape==(l.width,)and np.all(target<=1),'bounded second plane')
    piv={}
    for j in range(B.shape[1]):
        v=as_int(B[:,j]);co=1<<j
        while v:
            h=v.bit_length()-1
            if h in piv:p,c=piv[h];v^=p;co^=c
            else:piv[h]=(v,co);break
    v=as_int(target);co=0
    while v:
        h=v.bit_length()-1;require(h in piv,'second plane outside exact geometric span');p,c=piv[h];v^=p;co^=c
    coef=np.array([(co>>j)&1 for j in range(B.shape[1])],dtype=np.uint8);require(np.array_equal((B@coef)&1,target),'independent second plane reconstruction');return co,B.shape[1],len(piv)
def evaluate(l,co):
    B=basis(l);require(type(co)is int and 0<=co<1<<B.shape[1],'bounded exact coefficient descriptor');v=np.array([(co>>j)&1 for j in range(B.shape[1])],dtype=np.uint8);return (B@v)&1
def descriptors(l,y,planes):
    require(type(l)is Layout and type(y)is np.ndarray and y.dtype==np.int64 and y.shape==(l.width,)and planes in(2,3)and np.all(y>=-MAX//2)and np.all(y<=MAX//2)and not np.any(y&1),'exact even Walsh integer spectrum')
    z=y//2;m=l.width.bit_length()-1;low=(z&1).astype(np.uint8);mask=sum(int(low[1<<j])<<j for j in range(m));require(np.array_equal(linear(mask,l.width),low),'first residual parity not linear')
    coef=0;k=rank=0;r=2*low.astype(np.int64)
    if planes==3:
        high=((z>>1)&1).astype(np.uint8);coef,k,rank=second_coeff(l,high);r+=4*high.astype(np.int64)
    require(not np.any((y-r)%(1<<planes)),'exact low planes remainder');q=(y-r)//(1<<planes)
    return mask,coef,k,rank,q
def encode(l,y,planes):
    mask,co,k,rank,q=descriptors(l,y,planes);m=l.width.bit_length()-1;mb=(m+7)//8;cb=(k+7)//8;p=MAGIC+bytes((planes,))+l.pin()+mask.to_bytes(mb,'little')+co.to_bytes(cb,'little')+pack(q);return p,dict(planes=planes,descriptor_bytes=4+32+mb+cb,rank=rank,basis_columns=k)
def decode(l,p):
    require(type(l)is Layout and type(p)is bytes and len(p)>40 and p[:3]==MAGIC and p[3]in(2,3)and p[4:36]==l.pin(),'exact geometric layout binding');planes=p[3];m=l.width.bit_length()-1;mb=(m+7)//8;mask=int.from_bytes(p[36:36+mb],'little');require(mask<1<<m,'noncanonical linear descriptor');pos=36+mb;r=2*linear(mask,l.width).astype(np.int64)
    if planes==3:
        k=m+m*(m-1)//2+len(l.keys)*m;cb=(k+7)//8;require(pos+cb<len(p),'truncated higher plane');co=int.from_bytes(p[pos:pos+cb],'little');pos+=cb;require(co<1<<k,'noncanonical second descriptor');r+=4*evaluate(l,co).astype(np.int64)
    q=unpack(p[pos:]);require(q.shape==(l.width,)and np.all(q>=-(MAX//(1<<planes)))and np.all(q<=MAX//(1<<planes)),'bounded geometric quotient');y=q*(1<<planes)+r;require(np.all(y>=-MAX//2)and np.all(y<=MAX//2),'exact reconstructed spectrum bound');return y

# Outer authenticated Page envelope already binds layout and exact original
# payload SHA; this separate transport omits the redundant 32-byte layout pin.
# It is not standalone: caller must independently verify original Page seal.
OUTER_MAGIC=b'WO1'
def outer_from_standalone(p):
    require(type(p)is bytes and p[:3]==MAGIC and p[3]in(2,3)and len(p)>40,'valid standalone geometric transport')
    return OUTER_MAGIC+p[3:4]+p[36:]
def decode_outer(l,p):
    require(type(p)is bytes and len(p)>8 and p[:3]==OUTER_MAGIC and p[3]in(2,3),'explicit outer-bound geometric transport')
    return decode(l,MAGIC+p[3:4]+l.pin()+p[4:])
