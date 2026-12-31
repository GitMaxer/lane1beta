"""Lossy chart delta candidate with orthogonal retraction and explicit
operator error certificate. Never substitutes for exact physical/semantic
behavior; caller chooses tolerance and retains exact source archive.
"""
import numpy as np
from .reliable_chart_delta import ChartDelta,_basis

def _quant(z,bits):
    qmax=2**(bits-1)-1
    scale=np.maximum(np.max(abs(z),axis=0),1e-15)/qmax
    raw=np.rint(z/scale).clip(-qmax,qmax).astype(np.int8 if bits==8 else np.int16)
    return raw,scale

def _polar(z):
    if not z.shape[1]:return z.copy()
    u,s,v=np.linalg.svd(z,full_matrices=False)
    if np.min(s)<.5:raise ValueError('quantized chart loses rank')
    return u@v

def quantized_candidate(delta,base,*,bits,epsilon):
    U=_basis(base)
    if type(delta)is not ChartDelta or bits not in (8,16) or not np.isfinite(epsilon) or not 0<=epsilon<=.2:raise ValueError('bounded candidate')
    if not delta.rank:return delta,dict(operator_error=0.,admitted=True,logical_bytes=0)
    # Validate exact source/base and orthogonality before quantization.
    delta.pair(U)
    qa,sa=_quant(delta.a,bits);qw,sw=_quant(delta.w,bits)
    a=_polar(qa.astype(float)*sa)
    w=qw.astype(float)*sw;w=_polar(w-U@(U.T@w))
    # cos/sin encode one principal angle; angular range [0,pi/2].
    qmax=2**bits-1;theta=np.arctan2(delta.s,delta.c);angle=np.rint(theta/(np.pi/2)*qmax).clip(0,qmax)
    t=angle/qmax*(np.pi/2)
    cand=ChartDelta(a,w,np.cos(t),np.sin(t),delta.base_pin)
    p=delta.project(np.eye(U.shape[0]),U);q=cand.project(np.eye(U.shape[0]),U)
    radius=float(np.linalg.norm(p-q,ord=2))
    logical=qa.nbytes+qw.nbytes+sa.nbytes+sw.nbytes+len(t)*(bits//8)
    return (cand if radius<=epsilon else delta),dict(operator_error=radius,admitted=bool(radius<=epsilon),logical_bytes=logical)
