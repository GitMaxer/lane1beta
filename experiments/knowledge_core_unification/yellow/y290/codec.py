"""Owner-qualified lossless dual observation lane archive (never new evidence)."""
from __future__ import annotations
import json,struct,zlib
from hashlib import sha256
import numpy as np
MAGIC=b'Y290v1\0'
MAX_TICKS=65536
MAX_META=65536
MODES=('plain','byteplane','xor','xor-byteplane','delta','delta-byteplane')

def canonical(m):
    if not isinstance(m,dict) or not all(m.get(k) for k in ('owner','source','encoder','pins')):
        raise ValueError('explicit source evidence')
    b=json.dumps(m,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    if len(b)>MAX_META:raise ValueError('metadata size')
    return b

def _array(x,n,d):
    a=np.asarray(x)
    if a.shape!=(n,d) or a.dtype!=np.dtype('<f4') or not np.isfinite(a).all():raise ValueError('physical shape or dtype')
    return np.ascontiguousarray(a)

def _transform(a,mode):
    u=a.view('<u4').copy()
    if mode.startswith('xor'):u[1:]=u[1:]^u[:-1]
    elif mode.startswith('delta'):u[1:]=u[1:]-u[:-1]
    b=u.view('u1').reshape(-1,4)
    if mode.endswith('byteplane'):b=b.T
    return b.tobytes()

def _inverse(b,mode,n,d):
    u=np.frombuffer(b,dtype='u1')
    if mode.endswith('byteplane'):u=np.ascontiguousarray(u.reshape(4,-1).T)
    u=u.view('<u4').reshape(n,d)
    if mode.startswith('xor'):u=np.bitwise_xor.accumulate(u,axis=0,dtype='<u4')
    elif mode.startswith('delta'):u=np.add.accumulate(u,axis=0,dtype='<u4')
    return u.view('<f4')

def _choose(a):
    # Deterministic byte accounting, no held-answer or model selection.
    return min((len(p),i,p) for i,m in enumerate(MODES) for p in (zlib.compress(_transform(a,m),9),))

def _bounded(p,n):
    d=zlib.decompressobj()
    out=d.decompress(p,n+1)
    if len(out)!=n or not d.eof or d.unconsumed_tail or d.unused_data:raise ValueError('compressed envelope')
    return out

def pack(raw,gated,winners,meta):
    w=np.asarray(winners);n=len(w) if w.ndim==1 else 0
    if not 1<=n<=MAX_TICKS or w.dtype.kind not in 'iu' or np.any((w<0)|(w>128)):raise ValueError('event counts')
    a=_array(raw,n,128);b=_array(gated,n,256);w=w.astype('u1')
    if np.any(b[w==0].view('<u4')!=0):raise ValueError('nonzero gated-empty bytes')
    m=canonical(meta);s=b[w>0];ln,i,p=_choose(a);lk,j,q=_choose(s)
    hd=MAGIC+struct.pack('<IIBBII',n,len(m),i,j,ln,lk)+m+w.tobytes()
    dense=sha256(a.tobytes()+b.tobytes()).digest()
    prefix=hd+p+q+dense
    return prefix+sha256(prefix).digest()

def unpack(blob,expected):
    off=len(MAGIC)
    if not isinstance(blob,bytes) or len(blob)<off+18+64 or not blob.startswith(MAGIC) or sha256(blob[:-32]).digest()!=blob[-32:]:raise ValueError('archive envelope')
    n,m,i,j,ln,lk=struct.unpack_from('<IIBBII',blob,off);off+=18
    if not 1<=n<=MAX_TICKS or m>MAX_META or i>=len(MODES) or j>=len(MODES) or off+m+n+ln+lk+64!=len(blob):raise ValueError('bounds')
    if blob[off:off+m]!=canonical(expected):raise ValueError('stale owner/source')
    off+=m;w=np.frombuffer(blob,'u1',n,off);off+=n
    if np.any(w>128):raise ValueError('event counts')
    k=int(np.count_nonzero(w))
    try:
        a=_inverse(_bounded(blob[off:off+ln],n*128*4),MODES[i],n,128);off+=ln
        s=_inverse(_bounded(blob[off:off+lk],k*256*4),MODES[j],k,256)
    except zlib.error as e:raise ValueError('invalid compressed payload') from e
    b=np.zeros((n,256),dtype='<f4');b[w>0]=s
    if not np.isfinite(a).all() or not np.isfinite(b).all() or sha256(a.tobytes()+b.tobytes()).digest()!=blob[-64:-32]:raise ValueError('dense lane digest')
    return a,b,w
