"""Lossless detached CA3 chart pole + sparse SDR numeric codec.
Exact current represented bytes only. No native owner authority or mutation.
"""
import hashlib,io,json,struct,sys
from dataclasses import dataclass
import numpy as np
from octonion_extension import action
MAGIC=b"Y50P1"
MAX_ROWS=512
def req(v,m):
    if not v:raise ValueError(m)
def sha(v):return hashlib.sha256(v.tobytes()).digest()
def bytes_key(key):
    req(type(key)in (tuple,list)and len(key)==4 and all(type(x)is str and 0<len(x)<=1024 for x in key),"bounded actual stable source key")
    b=json.dumps(key,separators=(",",":"),ensure_ascii=False).encode()
    req(len(b)<=4096,"bounded canonical source key");return b
def role_pack(x):
    req(type(x)is np.ndarray and x.dtype==np.float32 and x.shape==(64,)and np.isfinite(x).all(),"actual finite 64D role vector")
    if np.any(x[24:]!=0):return b"\x01"+x.tobytes()
    # Preserve all exact zero signs outside observed giver role support.
    sign=np.signbit(x[24:]);bits=sum(int(v)<<i for i,v in enumerate(sign))
    return b"\x00"+x[:24].tobytes()+bits.to_bytes(5,"little")
def readexact(f,n):
    b=f.read(n);req(len(b)==n,"complete bounded archive");return b
def role_unpack(f):
    kind=readexact(f,1)[0]
    if kind==1:return np.frombuffer(readexact(f,256),np.float32).copy()
    req(kind==0,"valid role encoding");x=np.zeros(64,np.float32);x[:24]=np.frombuffer(readexact(f,96),np.float32)
    bits=int.from_bytes(readexact(f,5),"little");x.view(np.uint32)[24:]=np.array([((bits>>i)&1)<<31 for i in range(40)],np.uint32)
    return x
@dataclass(frozen=True)
class Row:
    key:tuple
    anchor:np.ndarray
    geometry:np.ndarray
    pole:np.ndarray
    sdr:np.ndarray
    # exact native normalization denominators from observed geometry,
    # if none match then choose raw pole fallback
    norm_factors:tuple
def apply_factors(x,factors):
    out=x.copy()
    for f in factors:
        req(type(f)in (float,np.float32)and np.isfinite(f)and f>0.,"finite positive represented native normalization")
        out=(out/np.float32(f)).astype(np.float32)
    return out
def encode(rows):
    req(sys.byteorder=="little"and 0<len(rows)<=MAX_ROWS,"bounded little-endian numeric rows")
    anchors=[];lookup={};palette=set();record=[]
    for r in rows:
        key=bytes_key(r.key);anchor=role_pack(r.anchor);aid=(key,sha(r.anchor))
        if aid not in lookup:lookup[aid]=len(anchors);anchors.append((key,r.anchor))
        idx=lookup[aid]
        req(r.geometry.shape==r.pole.shape==(64,)and r.geometry.dtype==r.pole.dtype==np.float32 and np.isfinite(r.pole).all(),"actual finite pole")
        req(type(r.sdr)is np.ndarray and r.sdr.shape==(2048,)and r.sdr.dtype==np.float32 and np.isfinite(r.sdr).all(),"actual finite SDR row")
        axes=[i for i in range(8)if action(r.anchor,i).tobytes()==r.geometry.tobytes()]
        a=axes[0]if axes else 255
        factors=tuple(r.norm_factors)
        req(len(factors)<=2,"bounded observed normalization count")
        exact=apply_factors(r.geometry,factors).tobytes()==r.pole.tobytes()
        # Raw fallback never approximates a mismatched pole. Non-Q8 geometry
        # retained as exact sparse role vector (not FP64 chart recomputation).
        vals=r.sdr.view(np.uint32);indices=np.flatnonzero(vals);palette.update(int(vals[i])for i in indices)
        record.append((idx,a,factors if exact else None,r,indices))
    pal=sorted(palette);req(len(pal)<=65535,"bounded exact SDR palette");mp={v:i for i,v in enumerate(pal)}
    out=io.BytesIO();out.write(MAGIC);out.write(struct.pack("<HHH",len(rows),len(anchors),len(pal)));out.write(np.array(pal,dtype="<u4").tobytes())
    for key,anchor in anchors:
        out.write(struct.pack("<H",len(key)));out.write(key);out.write(hashlib.sha256(key).digest());out.write(sha(anchor));out.write(role_pack(anchor))
    counts=dict(chart_poles=0,explicit_geometry=0,raw_poles=0,palette_values=len(pal),sdr_nonzero=0)
    for idx,axis,factors,r,indices in record:
        out.write(struct.pack("<HBBH",idx,axis,len(factors)if factors is not None else 255,len(indices)))
        out.write(sha(r.pole));out.write(sha(r.sdr))
        if factors is None:
            out.write(r.pole.tobytes());counts["raw_poles"]+=1
        else:
            if axis==255:out.write(role_pack(r.geometry));counts["explicit_geometry"]+=1
            else:counts["chart_poles"]+=1
            out.write(np.array(factors,dtype="<f4").tobytes())
        # Exact value palette + 11-bit physical row coordinate. Use one byte
        # palette up to 256 distinct nonzero values, otherwise uint16.
        for i in indices:
            v=mp[int(r.sdr.view(np.uint32)[i])]
            out.write(struct.pack("<HB"if len(pal)<=256 else"<HH",int(i),v))
        counts["sdr_nonzero"]+=len(indices)
    payload=out.getvalue();return payload,counts
def decode(blob):
    req(sys.byteorder=="little"and type(blob)is bytes and len(blob)<=MAX_ROWS*10000,"bounded little-endian numeric payload")
    f=io.BytesIO(blob);req(readexact(f,5)==MAGIC,"exact codec version")
    n,na,npal=struct.unpack("<HHH",readexact(f,6));req(0<n<=MAX_ROWS and 0<na<=n,"bounded row/anchor counts")
    pal=np.frombuffer(readexact(f,4*npal),dtype="<u4");req(len(set(map(int,pal)))==npal and not np.any(pal==0),"unique nonzero bit palette")
    anchors=[];keys=set()
    for _ in range(na):
        size=struct.unpack("<H",readexact(f,2))[0];req(0<size<=4096,"bounded key size")
        rawkey=readexact(f,size);key=json.loads(rawkey);b=bytes_key(key);req(b==rawkey and readexact(f,32)==hashlib.sha256(b).digest(),"exact canonical source key");digest=readexact(f,32);anchor=role_unpack(f)
        req(sha(anchor)==digest and (b,digest)not in keys,"exact unique source anchor")
        keys.add((b,digest));anchors.append((tuple(key),anchor))
    out=[]
    for _ in range(n):
        idx,axis,nf,count=struct.unpack("<HBBH",readexact(f,6));req(idx<na and axis in (*range(8),255)and nf in (0,1,2,255)and count<=2048,"bounded row header")
        pole_sha=readexact(f,32);sdr_sha=readexact(f,32);key,anchor=anchors[idx]
        if nf==255:pole=np.frombuffer(readexact(f,256),np.float32).copy()
        else:
            geom=role_unpack(f)if axis==255 else action(anchor,axis)
            factors=tuple(np.frombuffer(readexact(f,4*nf),dtype="<f4"));pole=apply_factors(geom,factors)
        sdr=np.zeros(2048,np.uint32);prev=-1
        for _ in range(count):
            i,v=struct.unpack("<HB"if npal<=256 else "<HH",readexact(f,3 if npal<=256 else 4))
            req(prev<i<2048 and v<npal,"exact ordered sparse SDR entry");sdr[i]=pal[v];prev=i
        sdr=sdr.view(np.float32);req(sha(pole)==pole_sha and sha(sdr)==sdr_sha,"exact represented native numeric row bytes")
        out.append((key,pole,sdr))
    req(not f.read(1),"no trailing numeric payload")
    return out
