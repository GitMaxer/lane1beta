"""Strong generic exact signed-word block bitpacking/GCD/delta/zlib.
Same codec for flat and geometry. Bounded decode, no source values.
"""
from functools import reduce
from math import gcd
import struct,zlib
import numpy as np
from ..hkb.contract import require
MAX=1<<52;MAGIC=b'WB1';HEADER=struct.Struct('<3sHBB')
def varint(x):
    require(type(x)is int and 0<x<=MAX,'bounded positive factor');out=[]
    while x>=128:out.append((x&127)|128);x>>=7
    out.append(x);return bytes(out)
def read_varint(data,pos):
    x=0;shift=0;start=pos
    for _ in range(8):
        require(pos<len(data),'truncated factor');v=data[pos];pos+=1;x|=(v&127)<<shift
        if not v&128:
            require(0<x<=MAX and data[start:pos]==varint(x),'noncanonical factor');return x,pos
        shift+=7
    raise ValueError('factor overflow')
def raw_blocks(v,k):
    require(type(v)is np.ndarray and v.dtype==np.int64 and 0<len(v)<=512 and np.all(v>=-MAX)and np.all(v<=MAX),'bounded signed word array')
    u=np.where(v>=0,2*v,-2*v-1).astype(np.uint64);out=bytearray()
    for i in range(0,len(u),k):
        a=u[i:i+k];w=int(np.max(a,initial=0)).bit_length();out.append(w)
        if w:
            mat=((a[None,:]>>np.arange(w,dtype=np.uint64)[:,None])&1).astype(np.uint8);out.extend(np.packbits(mat,axis=1,bitorder='little').tobytes())
    return bytes(out)
def unpack_blocks(data,n,k):
    out=np.empty(n,dtype=np.int64);pos=0
    for i in range(0,n,k):
        require(pos<len(data),'truncated bitwidth');w=data[pos];pos+=1;size=min(k,n-i);nb=(size+7)//8;require(w<=54 and pos+w*nb<=len(data),'bounded packed block')
        if not w:out[i:i+size]=0;continue
        mat=np.frombuffer(data,dtype=np.uint8,count=w*nb,offset=pos).reshape(w,nb);pos+=w*nb
        if size%8:require(np.all(mat[:,-1]>>(size%8)==0),'noncanonical padding bits')
        bits=np.unpackbits(mat,axis=1,count=size,bitorder='little').astype(np.uint64);u=np.sum(bits<<np.arange(w,dtype=np.uint64)[:,None],axis=0,dtype=np.uint64);require(int(np.max(u,initial=0)).bit_length()==w,'noncanonical bitwidth')
        v=(u>>1).astype(np.int64);v=np.where(u&1,-v-1,v);require(np.all(v>=-MAX)and np.all(v<=MAX),'signed word range');out[i:i+size]=v
    require(pos==len(data),'trailing packed bytes');return out
def pack(v):
    require(type(v)is np.ndarray and v.dtype==np.int64 and 0<len(v)<=512 and np.all(v>=-MAX//2)and np.all(v<=MAX//2),'bounded exact input spectrum')
    best=None
    for delta in (False,True):
        z=np.diff(v,prepend=np.int64(0))if delta else v
        common=reduce(gcd,(abs(int(i))for i in z),0);factors=sorted({1,common if common>1 else 1,(common&-common)if common>1 else 1})
        for f in factors:
            a=z//f;require(np.array_equal(a*f,z),'exact factor')
            for log in range(4,10):
                raw=raw_blocks(a,1<<log);compressed=zlib.compress(raw,9)
                for zipped,body in ((False,raw),(True,compressed)):
                    flags=int(zipped)|(2 if delta else 0)|(4 if f>1 else 0);p=HEADER.pack(MAGIC,len(v),log,flags)+(varint(f)if f>1 else b'')+body
                    if best is None or (len(p),p)<(len(best),best):best=p
    return best
def unpack(packet):
    require(type(packet)is bytes and HEADER.size<=len(packet)<=131072,'bounded packed transport');magic,n,log,flags=HEADER.unpack(packet[:HEADER.size]);require(magic==MAGIC and 1<=n<=512 and 4<=log<=9 and flags<8,'exact bitpack header');pos=HEADER.size;f=1
    if flags&4:f,pos=read_varint(packet,pos);require(f>1,'noncanonical factor flag')
    data=packet[pos:]
    if flags&1:
        limit=16*n+1024
        try:z=zlib.decompressobj();data=z.decompress(data,limit+1)
        except zlib.error as exc:raise ValueError('malformed compressed blocks')from exc
        require(z.eof and not z.unused_data and not z.unconsumed_tail and len(data)<=limit,'bounded exact compressed blocks')
    a=unpack_blocks(data,n,1<<log);require(np.all(a>=-(MAX//f))and np.all(a<=MAX//f),'factor overflow');v=a*f
    if flags&2:v=np.cumsum(v,dtype=np.int64)
    require(np.all(v>=-MAX//2)and np.all(v<=MAX//2),'exact decoded spectrum range');return v
