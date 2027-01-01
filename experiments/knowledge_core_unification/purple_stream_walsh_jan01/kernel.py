"""Experimental streamed exact int64 Walsh candidate backend, no authority."""
from pathlib import Path
from hashlib import sha256
from time import perf_counter_ns
from sys import getsizeof
import ctypes,os
import numpy as np
from ..hkb.contract import require
from ..purple_integer_residual_jan01.decoder import Layout,Q
_LIB=None;_META={};SENTINEL=np.iinfo(np.int64).min

def load():
    global _LIB
    if _LIB is None:
        t=perf_counter_ns();p=os.environ.get('PURPLE_STREAM_WALSH_LIB');require(type(p)is str and Path(p).is_file(),'explicit trusted native streamed Walsh kernel required');dll=ctypes.CDLL(p)
        for name in ('purple_forward','purple_adjoint'):
            fn=getattr(dll,name);fn.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*6;fn.restype=ctypes.c_int
        _LIB=dll;_META.update(load_ns=perf_counter_ns()-t,library_bytes=Path(p).stat().st_size,library_sha256=sha256(Path(p).read_bytes()).hexdigest())
    return _LIB
def status():return dict(_META)
class Kernel:
    """One bounded transient marshal per current solve; never retained."""
    def __init__(self,l):
        t=perf_counter_ns();require(type(l)is Layout and l.width in(256,512)and 0<l.r<=l.width and 0<len(l.keys)<=16 and 0<len(l.keys)<=l.n and len(l.columns)==len(l.keys)and type(l.sign_bits)is bytes and len(l.sign_bits)==len(l.keys)*l.width//8,'bounded exact layout')
        require(all(type(c)is bytes and len(c)>0 and len(c)%6==0 for c in l.columns)and sum(map(len,l.columns))==6*l.n,'exact canonical column shape')
        self.l=l;self.dll=load();self.sign=np.frombuffer(l.sign_bits,dtype=np.uint8);self.col=np.ascontiguousarray(np.frombuffer(b''.join(l.columns),dtype='<u2'),dtype=np.uint16)
        offsets=[0]
        for c in l.columns:offsets.append(offsets[-1]+len(c)//2)
        self.off=np.array(offsets,dtype=np.uint16);self.tmp=np.empty(l.width,dtype=np.int64)
        require(self.off[-1]==3*l.n and self.col.shape==(3*l.n,)and self.sign.flags.c_contiguous and self.col.flags.c_contiguous and self.off.flags.c_contiguous,'native exact marshaled shape');self.marshal_ns=perf_counter_ns()-t
    def work(self):
        # Conservative known marshal, scratch/input/output and overhead; no
        # shared source values persisted. Actual l already retained factor.
        return sum(a.nbytes for a in (self.sign,self.col,self.off,self.tmp))+16*max(self.l.r,self.l.width)+4096
    def invoke(self,name,v):
        l=self.l;forward=name=='purple_forward';n=l.r if forward else l.width;outn=l.width if forward else l.r;bound=Q if forward else 4*l.n*Q
        require(type(v)is np.ndarray and v.dtype==np.int64 and v.shape==(n,)and np.all(v>=-bound)and np.all(v<=bound),'exact int64 input bounds')
        v=np.ascontiguousarray(v);out=np.full(outn,SENTINEL,dtype=np.int64);code=getattr(self.dll,name)(l.width,l.n,len(l.keys),self.sign.ctypes.data,self.col.ctypes.data,self.off.ctypes.data,v.ctypes.data,out.ctypes.data,self.tmp.ctypes.data);limit=4*l.n*Q if forward else 8*l.n*l.width*Q
        require(code==0 and np.all(out>=-limit)and np.all(out<=limit),'native exact Walsh output refused');return out
    def forward(self,x):return self.invoke('purple_forward',x)
    def adjoint(self,y):return self.invoke('purple_adjoint',y)
