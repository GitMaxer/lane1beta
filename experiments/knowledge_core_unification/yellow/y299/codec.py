"""Lossless adaptive precision for observed antipodal event coordinates."""
from __future__ import annotations
import json,struct,zlib
from hashlib import sha256
import numpy as np
MAGIC=b'Y299v1\0'
MAX_TICKS=65536
MAX_META=65536
MODES=('raw64','raw64-plane','raw64-xor','raw64-xor-plane','exact32','exact32-plane','mixed','mixed-plane')

def canonical(m):
    if not isinstance(m,dict) or not all(m.get(k) for k in ('owner','encoder','source','pins','lane')):raise ValueError('source metadata')
    b=json.dumps(m,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    if len(b)>MAX_META:raise ValueError('metadata')
    return b

def plane(a):
    return a.view('u1').reshape(-1,a.dtype.itemsize).T.tobytes()
def unplane(b,itemsize,dtype,n,d):
    return np.ascontiguousarray(np.frombuffer(b,dtype='u1').reshape(itemsize,-1).T).view(dtype).reshape(n,d)
def bounded(p,n):
    d=zlib.decompressobj();x=d.decompress(p,n+1)
    if len(x)!=n or not d.eof or d.unconsumed_tail or d.unused_data:raise ValueError('compressed size')
    return x

def modes(a):
    a=np.asarray(a)
    if a.ndim!=2 or a.shape[1] not in (128,256) or not 1<=len(a)<=MAX_TICKS or a.dtype!=np.dtype('<f8') or not np.isfinite(a).all():raise ValueError('finite exact FP64 observed lane')
    a=np.ascontiguousarray(a,dtype='<f8');u=a.view('<u8');delta=u.copy();delta[1:]=u[1:]^u[:-1]
    result=[(0,0,a.tobytes()),(1,0,plane(a)),(2,0,delta.tobytes()),(3,0,plane(delta))]
    with np.errstate(over='ignore',invalid='ignore'):
        f=a.astype('<f4');same=f.astype('<f8').view('<u8')==u
    miss=~same;k=int(miss.sum())
    if not k:result.extend([(4,0,f.tobytes()),(5,0,plane(f))])
    else:
        f[miss]=0.;mask=np.packbits(miss.ravel(),bitorder='little').tobytes();ex=u[miss]
        result.extend([(6,k,f.tobytes()+mask+ex.tobytes()),(7,k,plane(f)+mask+plane(ex))])
    return a,result

def pack(x,meta,*,raw_only=False):
    a,opts=modes(x);n,d=a.shape;m=canonical(meta)
    if raw_only:opts=opts[:4]
    _,i,k,p=min((len(p),i,k,p) for i,k,data in opts for p in (zlib.compress(data,9),))
    head=MAGIC+struct.pack('<6I',n,d,len(m),i,k,len(p))+m+p+sha256(a.tobytes()).digest()
    return head+sha256(head).digest()

def unpack(blob,expected):
    off=len(MAGIC)
    if not isinstance(blob,bytes) or not blob.startswith(MAGIC) or len(blob)<off+24+64 or sha256(blob[:-32]).digest()!=blob[-32:]:raise ValueError('envelope')
    n,d,m,i,k,l=struct.unpack_from('<6I',blob,off);off+=24
    if not 1<=n<=MAX_TICKS or d not in (128,256) or m>MAX_META or i>=len(MODES) or k>n*d or off+m+l+64!=len(blob) or (i<6 and k!=0) or (i>=6 and not k):raise ValueError('bounds')
    if blob[off:off+m]!=canonical(expected):raise ValueError('owner/source mismatch')
    off+=m;N=n*d;masklen=(N+7)//8;size=N*8 if i<4 else N*4 if i<6 else N*4+masklen+8*k
    try:b=bounded(blob[off:off+l],size)
    except zlib.error as e:raise ValueError('compressed payload') from e
    if i<4:
        u=unplane(b,8,'<u8',n,d) if i in (1,3) else np.frombuffer(b,dtype='<u8').reshape(n,d)
        if i>=2:u=np.bitwise_xor.accumulate(u,axis=0,dtype='<u8')
        a=u.view('<f8')
    else:
        main=b[:N*4];f=unplane(main,4,'<f4',n,d) if i in (5,7) else np.frombuffer(main,dtype='<f4').reshape(n,d)
        if not np.isfinite(f).all():raise ValueError('nonfinite base')
        a=f.astype('<f8')
        if i>=6:
            mask=np.unpackbits(np.frombuffer(b[N*4:N*4+masklen],dtype='u1'),bitorder='little')
            if np.any(mask[N:]) or int(mask[:N].sum())!=k:raise ValueError('exception mask')
            ex=b[N*4+masklen:];v=unplane(ex,8,'<u8',1,k).reshape(-1) if i==7 else np.frombuffer(ex,dtype='<u8')
            a.view('<u8').reshape(-1)[mask[:N].astype(bool)]=v
    if not np.isfinite(a).all() or sha256(a.tobytes()).digest()!=blob[-64:-32]:raise ValueError('dense digest')
    return a
