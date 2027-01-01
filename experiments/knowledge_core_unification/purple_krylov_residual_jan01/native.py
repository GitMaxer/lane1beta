"""Explicit optional local C99 kernel, never auto-loaded/default. Build first.
No network, no compiler subprocess in a read. No committed binary artifact.
"""
import ctypes,os
from time import perf_counter_ns
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..hkb.contract import require
from .solver import Operator
_LIB=None
_META={}
def load():
    global _LIB
    if _LIB is None:
        t=perf_counter_ns();path=os.environ.get('PURPLE_KRYLOV_LIB');require(type(path)is str and Path(path).is_file(),'explicit compiled experimental kernel required');dll=ctypes.CDLL(path);dll.purple_normal.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*3+[ctypes.c_void_p]*2;dll.purple_normal.restype=ctypes.c_int;_LIB=dll;_META.update(load_ns=perf_counter_ns()-t,library_bytes=Path(path).stat().st_size,library_sha256=sha256(Path(path).read_bytes()).hexdigest())
    return _LIB
def status():return dict(_META)
class NativeOperator(Operator):
    def __init__(self,l):
        super().__init__(l);self.lib=load();self.s=np.ascontiguousarray(self.s,dtype=np.int8);self.col32=np.ascontiguousarray(self.ci,dtype=np.int32);self.offsets=np.array([0,*np.cumsum([len(x)for x in l.cols()])],dtype=np.int32);self.scratch=np.empty(self.s.shape,dtype=float);self.signal=np.empty(l.width,dtype=float)
        require(self.s.shape==(len(l.keys),l.width)and self.offsets.shape==(len(l.keys)+1,)and len(self.col32)==l.q and all(len(set(c))==len(c)for c in l.cols()),'native canonical geometry buffers')
    def normal(self,x):
        require(type(x)is np.ndarray and x.dtype==np.float64 and x.shape==(self.l.r,)and x.flags.c_contiguous,'native exact candidate shape');out=np.empty_like(x);code=self.lib.purple_normal(out.ctypes.data,x.ctypes.data,self.s.ctypes.data,self.offsets.ctypes.data,self.col32.ctypes.data,len(self.l.keys),self.l.width,self.l.r,self.scratch.ctypes.data,self.signal.ctypes.data);require(code==0,'native normal refused');return out
    def resident_arrays(self):return super().resident_arrays()+self.col32.nbytes+self.offsets.nbytes+self.scratch.nbytes+self.signal.nbytes
