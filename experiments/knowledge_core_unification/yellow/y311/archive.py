"""Lossless physical recurrence archive using actual minimum zonal winner envelopes."""
from __future__ import annotations
import json,struct,zlib
from hashlib import sha256
import numpy as np
from ..y292.envelope import replay,decompose
from ..y268.audit import decode
MAGIC=b'Y311v1\0'
MAX_TICKS=65536
MAX_META=65536
MODES=('raw','raw-plane','raw-xor','raw-xor-plane','envelope','envelope-plane')

def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def graph(rec):
    """Reuse exact Y287 source graph receipt and canonical digest."""
    t=np.asarray(rec['targets']);w=decode(rec['weights']);p=decode(rec['initial']);b=float(rec['base_retention'])
    if t.ndim!=2 or t.shape[0]!=128 or t.shape!=w.shape or t.dtype.kind not in 'iu' or np.any((t<0)|(t>=128)) or p.shape!=(128,) or np.any((p<0)|(p>2)) or not np.isfinite(b) or np.any(w<0):raise ValueError('physical graph')
    return t,w,p,b,sha256(canonical(rec)).hexdigest()

def source_bytes(src):
    # -2 recurrence, -1 silent, 0/1 final zonal source, exact two-bit cell codes.
    return np.sum((src.astype('u1')+2).reshape(-1,4).astype('u1')<<np.array([0,2,4,6],dtype='u1'),axis=1,dtype='u1').tobytes()
def source_from(b,n):
    x=np.frombuffer(b,dtype='u1');return (((x[:,None]>>np.array([0,2,4,6],dtype='u1'))&3).astype('i1')-2).reshape(n,128)
def plane(x):return x.view('u1').reshape(-1,4).T.tobytes()
def unplane(b,n,dtype):
    return np.ascontiguousarray(np.frombuffer(b,dtype='u1').reshape(4,n).T).view(dtype).reshape(n)
def bounded(p,n):
    d=zlib.decompressobj();x=d.decompress(p,n+1)
    if len(x)!=n or not d.eof or d.unconsumed_tail or d.unused_data:raise ValueError('compressed envelope')
    return x
def meta_bytes(m,pin):
    if not isinstance(m,dict) or not all(m.get(k) for k in ('owner','source','encoder','pins')) or m.get('graph')!=pin:raise ValueError('physical source/graph metadata')
    z=canonical(m)
    if len(z)>MAX_META:raise ValueError('metadata')
    return z

def pack(raw,src,ach,rec,meta,*,raw_only=False):
    a=np.asarray(raw);s=np.asarray(src);h=np.asarray(ach,dtype='<f8');t,w,p,b,pin=graph(rec)
    n=len(a) if a.ndim==2 else 0
    if not 1<=n<=MAX_TICKS or a.shape!=(n,128) or a.dtype!=np.dtype('<f4') or not np.isfinite(a).all() or np.any((a<0)|(a>2)) or s.shape!=a.shape or s.dtype.kind not in 'iu' or np.any((s< -2)|(s>1)) or not np.array_equal(s==-1,a==0) or h.shape!=(n,) or not np.isfinite(h).all():raise ValueError('physical observation')
    a=np.ascontiguousarray(a);s=s.astype('i1');sb=source_bytes(s);hb=h.tobytes();mb=meta_bytes(meta,pin)
    u=a.view('<u4');dx=u.copy();dx[1:]=u[1:]^u[:-1]
    opts=[(0,a.tobytes()),(1,plane(a)),(2,dx.tobytes()),(3,plane(dx))]
    # Minimal envelope only carries actual visible zonal winner cells.
    v=np.where(s>=0,a,0.).astype('<f4')
    if not raw_only:
        check=replay(p,v,t,w,b,h)
        if np.array_equal(check.view('<u4'),a.view('<u4')):
            ev=a[s>=0];opts.extend([(4,ev.tobytes()),(5,plane(ev))])
    # Include source map and ACh in each candidate's compressed entropy model.
    _,i,payload=min((len(z),i,z) for i,data in opts for z in (zlib.compress(sb+hb+data,9),))
    hd=MAGIC+struct.pack('<4I',n,len(mb),i,len(payload))+mb+payload+sha256(a.tobytes()+s.tobytes()+hb).digest()
    return hd+sha256(hd).digest()

def unpack(blob,rec,expected):
    off=len(MAGIC)
    if not isinstance(blob,bytes) or not blob.startswith(MAGIC) or len(blob)<off+16+64 or sha256(blob[:-32]).digest()!=blob[-32:]:raise ValueError('archive envelope')
    n,m,i,l=struct.unpack_from('<4I',blob,off);off+=16
    if not 1<=n<=MAX_TICKS or m>MAX_META or i>=len(MODES) or off+m+l+64!=len(blob):raise ValueError('bounds')
    t,w,p,b,pin=graph(rec)
    if blob[off:off+m]!=meta_bytes(expected,pin):raise ValueError('owner/source/graph mismatch')
    off+=m;rawlen=n*128*4;prefix=n*32+n*8
    try:
        # Decompress within worst-case exact raw bound; winner count verified after unpacking.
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
        v=np.zeros((n,128),dtype='<f4');v[src>=0]=ev;a=replay(p,v,t,w,b,h)
    if not np.isfinite(a).all() or not np.array_equal(src==-1,a==0) or sha256(a.tobytes()+src.tobytes()+hb).digest()!=blob[-64:-32]:raise ValueError('exact physical reconstruction mismatch')
    return a,src,h
