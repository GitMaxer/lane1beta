"""Lossless archived four-tensor CA3 numeric bank codec/audit, no live owner."""
import hashlib,io,struct
import numpy as np
from pole_sdr_codec import decode as decode_numeric
MAGIC=b"Y51B1"
def req(v,m):
    if not v:raise ValueError(m)
def bank_digest(P,S,A,U):
    h=hashlib.sha256()
    for k,t in (("w_ca3_attractors",P),("w_ca3_sdr",S),("w_ca3_salience",A),("sdr_column_usage",U)):
        req(type(t)is np.ndarray and t.dtype==np.float32 and np.isfinite(t).all(),"actual finite native FP32 tensor")
        h.update(k.encode());h.update(str(tuple(t.shape)).encode());h.update(t.tobytes())
    return h.hexdigest()
def native_sdr(ids):
    # Independently express observed pinned native hash coordinates.
    v=np.zeros(2048,np.float32)
    for t in ids:
        req(type(t)is int and 0<=t<2**31,"valid actual native token receipt")
        for a,b in ((2654435761,0),(1597334677,31),(381271489,97)):v[(t*a+b)%2048]=1.
    return v
def pack(numeric,salience,usage,expected_digest):
    rows=decode_numeric(numeric);n=len(rows);P=np.stack([r[1]for r in rows]);S=np.stack([r[2]for r in rows])
    req(type(salience)is np.ndarray and salience.shape==(n,)and salience.dtype==np.float32 and type(usage)is np.ndarray and usage.shape==(2048,)and usage.dtype==np.float32,"actual native bank metadata shapes")
    req(bank_digest(P,S,salience,usage)==expected_digest,"exact entire native numeric bank")
    # Usage starts at 1 and increments exactly .25 for actual unique input columns.
    # Exact fallback raw FP32 if different profile, never approximate.
    diff=(usage.astype(np.float64)-1.)*4.;ival=diff.astype(np.int64)
    exact=np.array_equal(diff,ival)and np.all((ival>=0)&(ival<=65535))
    out=io.BytesIO();out.write(MAGIC);out.write(struct.pack("<IHB",len(numeric),n,int(exact)));out.write(bytes.fromhex(expected_digest));out.write(numeric);out.write(salience.tobytes())
    if exact:
        idx=np.flatnonzero(ival);out.write(struct.pack("<H",len(idx)))
        for i in idx:out.write(struct.pack("<HH",int(i),int(ival[i])))
    else:out.write(usage.tobytes())
    return out.getvalue(),dict(usage_sparse=bool(exact),usage_nonzero_increments=int(np.count_nonzero(diff)))
def unpack(blob):
    f=io.BytesIO(blob)
    def rd(n):
        b=f.read(n);req(len(b)==n,"complete bounded native bank payload");return b
    req(type(blob)is bytes and len(blob)<6*1024**2 and rd(5)==MAGIC,"exact codec version and cap")
    size,n,mode=struct.unpack("<IHB",rd(7));req(0<n<=512 and mode in (0,1)and size<=n*10000,"valid packed bank header")
    expected=rd(32).hex();rows=decode_numeric(rd(size));req(len(rows)==n,"exact encoded row count")
    A=np.frombuffer(rd(4*n),np.float32).copy()
    if mode:
        U=np.ones(2048,np.float32);count=struct.unpack("<H",rd(2))[0];req(count<=2048,"bounded sparse usage count");prev=-1
        for _ in range(count):
            i,v=struct.unpack("<HH",rd(4));req(prev<i<2048 and v>0,"ordered actual usage entries");prev=i;U[i]=np.float32(1.+.25*v)
    else:U=np.frombuffer(rd(8192),np.float32).copy()
    P=np.stack([r[1]for r in rows]);S=np.stack([r[2]for r in rows])
    req(not f.read(1)and bank_digest(P,S,A,U)==expected,"entire actual native numeric bank digest")
    return rows,A,U,expected
