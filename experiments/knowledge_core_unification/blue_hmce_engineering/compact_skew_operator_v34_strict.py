"""Immutable detached V34 companion, historical donor unchanged.
No native authority, no fitted efficacy, no default integration.
"""
from dataclasses import dataclass
import hashlib,json
import numpy as np
from compact_skew_operator_v34 import PairOperator,Compact,SkewCompact

def _array(b,dt,shape):
    return np.frombuffer(b,dtype=dt).reshape(shape)

def _sha(b):
    return hashlib.sha256(b).hexdigest()

def _input(x):
    if type(x)is not np.ndarray or x.dtype not in (np.dtype(np.float32),np.dtype(np.float64)) or x.ndim not in (1,2) or x.shape[-1]!=64 or (x.ndim==2 and not 1<=len(x)<=65536):
        raise ValueError("bounded real float32/64 native64 input")
    x=np.array(x,order="C",copy=True)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite input")
    return x

@dataclass(frozen=True,slots=True,init=False)
class StrictOperator:
    """Normal Python ownership and immutable arrays, not arbitrary-code isolation."""
    _mode:str
    _rank:int
    _cap:int
    _p:bytes
    _q:bytes
    _left:bytes
    _right:bytes
    _k:bytes
    _upper:bytes
    _receipt:bytes
    _pin:str

    def __init__(self,mode,dense=None,rank_cap=16):
        if mode not in ("pair","factor","skew"):
            raise ValueError("declared operator mode")
        if mode=="pair":
            if dense is not None:
                raise ValueError("fixed pair consumes no learned dense operator")
            obj=PairOperator();p,q=obj.p,obj.q;rank=cap=0
            left=right=k=upper=b""
            receipt=dict(mode="pair",fixed_pair_digest=obj.digest())
        else:
            if type(dense)is not np.ndarray or dense.dtype!=np.dtype(np.float64) or dense.shape!=(64,64) or not np.isfinite(dense).all():
                raise ValueError("exact finite FP64 dense64 operator")
            dense=np.array(dense,copy=True,order="C")
            obj=Compact(dense,rank_cap)if mode=="factor"else SkewCompact(dense,rank_cap)
            p,q=obj.pairs.p,obj.pairs.q;rank,cap=obj.rank,obj.rank_cap
            left=(obj.left if mode=="factor"else obj.basis).tobytes()
            right=obj.right.tobytes()if mode=="factor"else b""
            k=obj.k.tobytes()if mode=="skew"else b""
            upper=obj.upper.tobytes()if mode=="skew"else b""
            receipt=dict(obj.receipt)
        pb,qb=p.astype("<i8").tobytes(),q.astype("<i8").tobytes()
        # Copy canonical receipts and all represented factors; no caller or
        # donor object's arrays survive as mutable aliases.
        rec=json.dumps(receipt,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
        pin=_sha(b"V34strict-v1\0"+mode.encode()+bytes([rank,cap])+pb+qb+left+right+k+upper+rec)
        for key,val in (("_mode",mode),("_rank",rank),("_cap",cap),("_p",pb),("_q",qb),("_left",left),("_right",right),("_k",k),("_upper",upper),("_receipt",rec),("_pin",pin)):
            object.__setattr__(self,key,val)

    @property
    def receipt(self):
        # A caller may edit its own copy, never the owner's stored certificate.
        r=json.loads(self._receipt)
        r["strict_state_sha"]=self._pin
        return r

    def apply(self,x):
        x=_input(x)
        if self._mode!="pair":
            x=x.astype(np.float64,copy=False)
        p,q=_array(self._p,"<i8",(32,)),_array(self._q,"<i8",(32,))
        y=np.empty_like(x);y[...,q]=x[...,p];y[...,p]=-x[...,q]
        if self._mode=="factor":
            L=_array(self._left,np.float64,(64,self._cap));R=_array(self._right,np.float64,(self._cap,64))
            y=y+(x@R.T)@L.T
        elif self._mode=="skew":
            U=_array(self._left,np.float64,(64,self._cap));K=_array(self._k,np.float64,(self._cap,self._cap))
            y=y+((x@U)@K.T)@U.T
        if not np.isfinite(y).all():raise ValueError("nonfinite compact output")
        return y
