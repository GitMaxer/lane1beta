"""Equivalent exact Walsh low-plane decoder, no dense GF2 matrix retained."""
import numpy as np
from ..hkb.contract import require
from ..purple_integer_residual_jan01.decoder import Layout
from ..purple_geometric_bitplanes_jan01.bitpack import unpack,MAX
from ..purple_geometric_bitplanes_jan01.parity import OUTER_MAGIC
REVERSE=bytes(int(f'{i:08b}'[::-1],2)for i in range(256))
def row_masks(w):
    require(w in(256,512),'exact Walsh width');m=w.bit_length()-1;full=(1<<w)-1;out=[]
    for j in range(m):
        step=1<<j;pattern=((1<<step)-1)<<step;out.append(pattern*(full//((1<<(2*step))-1)))
    return tuple(out)
def lin(mask,rows):
    require(type(mask)is int and 0<=mask<1<<len(rows),'bounded linear mask');v=0
    while mask:
        bit=mask&-mask;j=bit.bit_length()-1;v^=rows[j];mask^=bit
    return v
def array(v,w):
    require(type(v)is int and 0<=v<1<<w,'bounded plane bitset');return np.unpackbits(np.frombuffer(v.to_bytes(w//8,'little'),np.uint8),bitorder='little')
def evaluate(l,co):
    require(type(l)is Layout and l.width in(256,512)and len(l.sign_bits)==len(l.keys)*l.width//8,'exact signed layout');w=l.width;m=w.bit_length()-1;k=m+m*(m-1)//2+len(l.keys)*m;require(type(co)is int and 0<=co<1<<k,'exact coefficient span');rows=row_masks(w);mask=(1<<m)-1;v=lin(co&mask,rows);pos=m
    for i in range(m):
        for j in range(i+1,m):
            if (co>>pos)&1:v^=rows[i]&rows[j]
            pos+=1
    for s in range(len(l.keys)):
        a=(co>>pos)&mask;pos+=m
        if a:
            sg=int.from_bytes(l.sign_bits[s*(w//8):(s+1)*(w//8)].translate(REVERSE),'little');v^=sg&lin(a,rows)
    require(pos==k,'exact coefficient order');return array(v,w)
def decode_outer(l,p):
    require(type(l)is Layout and type(p)is bytes and len(p)>8 and p[:3]==OUTER_MAGIC and p[3]in(2,3),'exact outer-bound geometric transport');w=l.width;planes=p[3];m=w.bit_length()-1;mb=(m+7)//8;mask=int.from_bytes(p[4:4+mb],'little');require(mask<1<<m,'noncanonical linear descriptor');pos=4+mb;r=2*array(lin(mask,row_masks(w)),w).astype(np.int64)
    if planes==3:
        k=m+m*(m-1)//2+len(l.keys)*m;cb=(k+7)//8;require(pos+cb<len(p),'truncated quadratic descriptor');co=int.from_bytes(p[pos:pos+cb],'little');pos+=cb;require(co<1<<k,'noncanonical quadratic descriptor');r+=4*evaluate(l,co).astype(np.int64)
    q=unpack(p[pos:]);require(q.shape==(w,)and np.all(q>=-(MAX//(1<<planes)))and np.all(q<=MAX//(1<<planes)),'bounded outer quotient');y=q*(1<<planes)+r;require(np.all(y>=-MAX//2)and np.all(y<=MAX//2),'exact reconstructed spectrum bound');return y
