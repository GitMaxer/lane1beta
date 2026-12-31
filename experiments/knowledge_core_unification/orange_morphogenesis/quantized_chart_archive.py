"""M233: bounded deterministic candidate transport, tied to the exact
trusted chart record. Recompute candidate canonical bytes and spectral
error on open. The exact archive remains required, no independent source
authority, no claim of bitwise native decisions or standalone storage gain.
"""
import struct
from hashlib import sha256
import numpy as np
from .compact_chart_archive import unpack,_digest,MAX_D,MAX_R
from .reliable_chart_delta import ChartDelta,_basis,_pin
from .quantized_chart_delta import _quant,_polar

MAGIC=b'QCD1'
HEADER=struct.Struct('<4sBHHH32s32s32s')

def _policy(bits,epsilon):
    if type(bits)is not int or bits not in (8,16) or type(epsilon) not in (int,float) or not np.isfinite(epsilon) or not 0<=epsilon<=.2:raise ValueError('bounded candidate policy')

def _payload(delta,bits):
    k=delta.rank
    if not k:return b''
    qa,sa=_quant(delta.a,bits);qw,sw=_quant(delta.w,bits)
    qmax=2**bits-1;theta=np.arctan2(delta.s,delta.c)
    if np.any(theta<0) or np.any(theta>np.pi/2):raise ValueError('canonical principal angles required')
    angle=np.rint(theta/(np.pi/2)*qmax).clip(0,qmax)
    signed='<i1' if bits==8 else '<i2';unsigned='<u1' if bits==8 else '<u2'
    return b''.join(np.asarray(z,dtype=dt,order='C').tobytes() for z,dt in ((qa,signed),(qw,signed),(sa,'<f8'),(sw,'<f8'),(angle,unsigned)))

def _layout(payload,bits,d,r,k):
    b=bits//8;offset=0
    def take(dtype,n,shape):
        nonlocal offset
        a=np.frombuffer(payload,dtype=dtype,offset=offset,count=n).reshape(shape);offset+=a.nbytes;return a
    signed='<i1' if bits==8 else '<i2';unsigned='<u1' if bits==8 else '<u2'
    qa=take(signed,r*k,(r,k));qw=take(signed,d*k,(d,k));sa=take('<f8',k,(k,));sw=take('<f8',k,(k,));t=take(unsigned,k,(k,))
    if offset!=len(payload) or not all(np.isfinite(s).all() and (s>0).all() for s in (sa,sw)) or np.any(qa < -(2**(bits-1)-1)) or np.any(qw < -(2**(bits-1)-1)):raise ValueError('invalid quantized coefficients')
    return qa,qw,sa,sw,t

def _decoded(payload,bits,exact,U):
    d,r=U.shape;k=exact.rank
    if not k:return exact
    qa,qw,sa,sw,angle=_layout(payload,bits,d,r,k)
    a=_polar(qa.astype(float)*sa);w=qw.astype(float)*sw;w=_polar(w-U@(U.T@w))
    t=angle.astype(float)/(2**bits-1)*(np.pi/2)
    return ChartDelta(a,w,np.cos(t),np.sin(t),exact.base_pin)

def operator_error(exact,candidate,base):
    """Small signed Gram operator for the projector difference.
    If D≫4k, avoids materializing D×D, preserving nonzero spectrum
    in exact arithmetic. FP64 numerical estimate, not interval arithmetic.
    """
    U=_basis(base)
    if exact.rank==0 and candidate.rank==0:return 0.
    a,b=exact.pair(U);c,d=candidate.pair(U)
    X=np.column_stack((b,a,d,c))
    sign=np.r_[np.ones(b.shape[1]),-np.ones(a.shape[1]),-np.ones(d.shape[1]),np.ones(c.shape[1])]
    _,R=np.linalg.qr(X,mode='reduced')
    z=(R*sign)@R.T;z=(z+z.T)*.5
    return float(np.max(np.abs(np.linalg.eigvalsh(z))))

def pack_candidate(exact_record,*,expected_base,expected_source_pin,expected_exact_digest,bits,epsilon):
    _policy(bits,epsilon);U=_basis(expected_base)
    if type(exact_record)is not bytes or sha256(exact_record).digest()!=_digest(expected_exact_digest):raise ValueError('trusted exact record required')
    exact=unpack(exact_record,expected_base=U,expected_source_pin=expected_source_pin)
    d,r=U.shape;k=exact.rank
    payload=_payload(exact,bits);candidate=_decoded(payload,bits,exact,U)
    error=operator_error(exact,candidate,U)
    if error>epsilon:raise ValueError('candidate exceeds numerical operator tolerance')
    head=HEADER.pack(MAGIC,bits,d,r,k,_digest(exact.base_pin),_digest(expected_source_pin),_digest(expected_exact_digest));record=head+payload
    return record+sha256(record).digest(),dict(operator_error=error,wire_bytes=len(record)+32)

def unpack_candidate(raw,exact_record,*,expected_base,expected_source_pin,expected_exact_digest,epsilon):
    U=_basis(expected_base)
    if type(raw)is not bytes or len(raw)<HEADER.size+32:raise ValueError('bounded immutable candidate record')
    magic,bits,d,r,k,base,source,exact_pin=HEADER.unpack_from(raw);_policy(bits,epsilon)
    if magic!=MAGIC or not 1<=r<=min(d,MAX_R) or not d<=MAX_D or not 0<=k<=r or U.shape!=(d,r):raise ValueError('bounded candidate geometry')
    expected_len=HEADER.size+32+k*((r+d+1)*(bits//8)+16)
    if len(raw)!=expected_len:raise ValueError('candidate record size')
    if base!=_digest(_pin(U)) or source!=_digest(expected_source_pin) or exact_pin!=_digest(expected_exact_digest):raise ValueError('stale candidate dependency')
    if sha256(raw[:-32]).digest()!=raw[-32:]:raise ValueError('corrupt candidate record')
    if type(exact_record)is not bytes or sha256(exact_record).digest()!=exact_pin:raise ValueError('trusted exact record unavailable')
    exact=unpack(exact_record,expected_base=U,expected_source_pin=expected_source_pin)
    if exact.rank!=k:raise ValueError('candidate and exact rank mismatch')
    payload=raw[HEADER.size:-32]
    if payload!=_payload(exact,bits):raise ValueError('noncanonical candidate payload')
    result=_decoded(payload,bits,exact,U);err=operator_error(exact,result,U)
    if err>epsilon:raise ValueError('candidate exceeds numerical operator tolerance')
    return result,dict(operator_error=err,wire_bytes=len(raw))
