"""Finite exact offline payload codec selection; no inferred tensor values.

All transforms operate on bytes in native logical tensor order. The selected
tag has a fixed decoder. Search pays the measured compression cost up front.
"""
from __future__ import annotations
import numpy as np,zlib
from .checkpoint_series import decompress
CODECS=("raw","zlib","shuffle","xor_shuffle","packbits","packbits_zlib")
def _matrix(raw,item):
    if type(item) is not int or item not in (1,2,4,8) or len(raw)%item:raise ValueError("tensor payload element width")
    return np.frombuffer(raw,dtype=np.uint8).reshape(-1,item)
def _shuffle(raw,item):
    return _matrix(raw,item).T.copy().tobytes()
def _unshuffle(raw,item):
    if len(raw)%item:raise ValueError("tensor shuffle size")
    return np.frombuffer(raw,dtype=np.uint8).reshape(item,-1).T.copy().tobytes()
def _xor(raw,item):
    a=_matrix(raw,item);b=a.copy()
    if len(a)>1:b[1:]=np.bitwise_xor(a[1:],a[:-1])
    return b.T.copy().tobytes()
def _unxor(raw,item):
    a=_matrix(_unshuffle(raw,item),item)
    return np.bitwise_xor.accumulate(a,axis=0).tobytes() if len(a) else b""
def choose(raw,item,*,is_bool=False,search=False):
    if type(raw) is not bytes:raise ValueError("payload bytes required")
    a=_matrix(raw,item)
    best=("raw",raw)
    def consider(tag,p):
        nonlocal best
        if len(p)+len(tag)<len(best[1])+len(best[0]):best=(tag,p)
    if raw:consider("zlib",zlib.compress(raw))
    if search and len(raw)>=32:
        if item>1:
            consider("shuffle",zlib.compress(_shuffle(raw,item)))
            consider("xor_shuffle",zlib.compress(_xor(raw,item)))
        if is_bool and item==1 and bool(np.all(a<=1)):
            bits=np.packbits(a.reshape(-1),bitorder="little").tobytes()
            consider("packbits",bits);consider("packbits_zlib",zlib.compress(bits))
    return best
def decode(tag,payload,n,item,*,is_bool=False,max_bytes=64*1024*1024):
    if tag not in CODECS or type(n) is not int or not 0<=n<=max_bytes or type(item) is not int or item not in (1,2,4,8) or n%item:raise ValueError("tensor payload codec bounds")
    if tag=="raw":raw=payload
    elif tag=="zlib":raw=decompress(payload,n,max_bytes)
    elif tag in ("shuffle","xor_shuffle"):
        if item==1:raise ValueError("invalid multi-byte tensor transform")
        x=decompress(payload,n,max_bytes);raw=_unshuffle(x,item) if tag=="shuffle" else _unxor(x,item)
    else:
        if not is_bool or item!=1 or n==0:raise ValueError("invalid bitpacked tensor type")
        count=(n+7)//8;bits=decompress(payload,count,max_bytes) if tag=="packbits_zlib" else payload
        if len(bits)!=count or n%8 and bits[-1]>>(n%8):raise ValueError("noncanonical bool padding")
        raw=np.unpackbits(np.frombuffer(bits,dtype=np.uint8),bitorder="little")[:n].tobytes()
    if len(raw)!=n:raise ValueError("exact tensor payload size")
    return raw
