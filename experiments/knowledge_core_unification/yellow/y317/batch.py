"""Exact bounded batch decode of existing Y311 physical archive blobs."""
from __future__ import annotations
from collections import defaultdict
from hashlib import sha256
import struct,zlib
import numpy as np
from ..y311.archive import (MAGIC,MAX_TICKS,MAX_META,MODES,graph,meta_bytes,source_from,unplane,unpack)

MAX_BATCH=32
MAX_REQUEST=4096
MAX_REPLAY_COORDS=2**20

def _replay_batch(t,w,p,b,env,chem):
    """FP32 recurrence, original edge order, independent batch rows; no cross-row sum."""
    env=np.asarray(env);chem=np.asarray(chem,dtype='<f8')
    if env.ndim!=3 or not 1<=env.shape[0]<=MAX_BATCH or env.shape[2]!=128 or not 1<=env.shape[1]<=MAX_TICKS or env.dtype!=np.dtype('<f4') or env.size>MAX_REPLAY_COORDS or chem.shape!=env.shape[:2] or not np.isfinite(chem).all() or not np.isfinite(env).all() or np.any((env<0)|(env>2)):
        raise ValueError('bounded batched physical inputs')
    n,k,_=env.shape
    # t,w,p,b prevalidated by graph(); repeat only shape check here.
    if t.ndim!=2 or t.shape!=w.shape or t.shape[0]!=128 or p.shape!=(128,):
        raise ValueError('physical graph shape')
    offsets=(128*np.arange(n,dtype=np.intp))[:,None,None]
    idx=(offsets+t[None]).ravel()
    retention=np.array([[np.float32(max(.35,min(.92,b*(.75+.5*max(0.,min(2.,float(a))))))) for a in row] for row in chem],dtype='<f4')
    prev=np.broadcast_to(p,(n,128)).astype('<f4',copy=True)
    out=np.empty_like(env)
    field=np.zeros(n*128,dtype='<f4')
    for j in range(k):
        field.fill(0.)
        np.add.at(field,idx,(prev[:,:,None]*w[None]).ravel())
        prev=np.clip(np.maximum(env[:,j],retention[:,j,None]*(np.float32(.85)*prev+np.float32(.15)*field.reshape(n,128))),0.,2.)
        out[:,j]=prev
    return out

def parse(blob,expected,pin):
    off=len(MAGIC)
    if not isinstance(blob,bytes) or not blob.startswith(MAGIC) or len(blob)<off+16+64 or sha256(blob[:-32]).digest()!=blob[-32:]:raise ValueError('archive envelope')
    n,m,i,l=struct.unpack_from('<4I',blob,off);off+=16
    if not 1<=n<=MAX_TICKS or m>MAX_META or i>=len(MODES) or off+m+l+64!=len(blob):raise ValueError('bounds')
    if blob[off:off+m]!=meta_bytes(expected,pin):raise ValueError('owner/source/graph mismatch')
    off+=m;rawlen=n*128*4;prefix=n*32+n*8
    try:
        dz=zlib.decompressobj();payload=dz.decompress(blob[off:off+l],prefix+rawlen+1)
        if not dz.eof or dz.unconsumed_tail or dz.unused_data or len(payload)<prefix or len(payload)>prefix+rawlen:raise ValueError('compressed bounds')
    except zlib.error as e:raise ValueError('compressed payload') from e
    src=source_from(payload[:n*32],n);hb=payload[n*32:prefix];h=np.frombuffer(hb,dtype='<f8');data=payload[prefix:];num=int(np.count_nonzero(src>=0))
    if not np.isfinite(h).all() or len(data)!=(rawlen if i<4 else num*4):raise ValueError('payload shape')
    if i<4:
        u=unplane(data,n*128,'<u4').reshape(n,128) if i in (1,3) else np.frombuffer(data,dtype='<u4').reshape(n,128)
        if i>=2:u=np.bitwise_xor.accumulate(u,axis=0,dtype='<u4')
        a=u.view('<f4')
    else:
        ev=unplane(data,num,'<f4') if i==5 else np.frombuffer(data,dtype='<f4')
        a=np.zeros((n,128),dtype='<f4');a[src>=0]=ev
    return i,a,src,h,hb,blob[-64:-32]

def finish(a,src,h,hb,d):
    if not np.isfinite(a).all() or not np.array_equal(src==-1,a==0) or sha256(a.tobytes()+src.tobytes()+hb).digest()!=d:
        raise ValueError('exact physical reconstruction mismatch')
    return a,src,h

def unpack_many(blobs,rec,expected):
    """Atomic validation over a bounded request, with no change in encoded bytes."""
    if len(blobs)!=len(expected) or not 1<=len(blobs)<=MAX_REQUEST:raise ValueError('request bounds')
    t,w,p,b,pin=graph(rec)
    parsed=[];groups=defaultdict(list);out=[None]*len(blobs);total=0
    for j,(blob,meta) in enumerate(zip(blobs,expected,strict=True)):
        row=parse(blob,meta,pin);mode,a,src,h,hb,d=row
        total+=a.size
        # Reject unbounded request before doing recurrence. Raw parse itself individually bounded.
        if total>MAX_REPLAY_COORDS*8:raise ValueError('request memory bound')
        parsed.append(row)
        if mode<4:out[j]=finish(a,src,h,hb,d)
        else:groups[len(a)].append(j)
    for k,index in groups.items():
        limit=min(MAX_BATCH,MAX_REPLAY_COORDS//(128*k))
        if not limit:
            for j in index:out[j]=unpack(blobs[j],rec,expected[j])
            continue
        for s in range(0,len(index),limit):
            ixi=index[s:s+limit]
            v=np.stack([parsed[j][1] for j in ixi]);h=np.stack([parsed[j][3] for j in ixi])
            results=_replay_batch(t,w,p,b,v,h)
            for i,j in enumerate(ixi):
                _,_,src,ch,hb,d=parsed[j];out[j]=finish(results[i].copy(),src,ch,hb,d)
    assert all(x is not None for x in out)
    return out
