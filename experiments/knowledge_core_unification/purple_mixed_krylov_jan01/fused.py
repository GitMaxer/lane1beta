"""Fused C99 CG stages for both precisions, exact independent candidate proof.
Variants are separately controlled to distinguish precision from language cost.
"""
from collections import Counter
from pathlib import Path
from time import perf_counter_ns
from hashlib import sha256
import ctypes,os
import numpy as np
from ..hkb.contract import require
from ..purple_integer_residual_jan01.decoder import Layout,Q
from ..purple_krylov_residual_jan01.solver import Operator,WORK
TOTAL_ITER=144;VARIANTS=('fused64','stage64_1','stage64','mixed1','mixed2');_LIB=None;_META={}
def load():
    global _LIB
    if _LIB is None:
        t=perf_counter_ns();p=os.environ.get('PURPLE_FUSED_LIB');require(type(p)is str and Path(p).is_file(),'explicit trusted fused library required');d=ctypes.CDLL(p)
        for name in ('purple_stage64','purple_stage32'):
            f=getattr(d,name);f.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*4+[ctypes.c_double]+[ctypes.c_void_p]*4;f.restype=ctypes.c_int
        _LIB=d;_META.update(load_ns=perf_counter_ns()-t,library_bytes=Path(p).stat().st_size,library_sha256=sha256(Path(p).read_bytes()).hexdigest())
    return _LIB
def status():return dict(_META)
class StageFailure(ValueError):
    def __init__(self,it):super().__init__('native fused stage refused');self.iterations=it
class FusedStage(Operator):
    def __init__(self,l,precision):
        super().__init__(l);require(precision in(32,64),'explicit precision');self.precision=precision;self.dtype=np.float32 if precision==32 else np.float64;self.lib=load();self.s=np.ascontiguousarray(self.s,dtype=np.int8);self.col32=np.ascontiguousarray(self.ci,dtype=np.int32);self.offsets=np.array([0,*np.cumsum([len(x)for x in l.cols()])],dtype=np.int32);self.scratch=np.empty(self.s.shape,dtype=self.dtype);self.signal=np.empty(l.width,dtype=self.dtype);self.vectors=np.empty(4*l.r,dtype=self.dtype)
        require(self.s.shape==(len(l.keys),l.width)and self.offsets.shape==(len(l.keys)+1,)and len(self.col32)==l.q and all(len(set(c))==len(c)for c in l.cols()),'fused canonical geometry buffers')
    def solve(self,y,scale,cap,tol):
        require(type(scale)is int and scale>0 and type(cap)is int and 1<=cap<=TOTAL_ITER and type(tol)is float and tol>0,'bounded stage');b=np.ascontiguousarray(self.adjoint(y.astype(float)/scale)/self.l.width,dtype=self.dtype);x=np.empty_like(b);it=ctypes.c_int(0);f=self.lib.purple_stage32 if self.precision==32 else self.lib.purple_stage64
        code=f(x.ctypes.data,b.ctypes.data,self.s.ctypes.data,self.offsets.ctypes.data,self.col32.ctypes.data,len(self.l.keys),self.l.width,self.l.r,cap,tol,self.scratch.ctypes.data,self.signal.ctypes.data,self.vectors.ctypes.data,ctypes.addressof(it))
        if code!=0:raise StageFailure(it.value)
        require(0<=it.value<=cap and np.isfinite(x).all(),'bounded fused candidate');return x,it.value
    def resident_arrays(self):return super().resident_arrays()+self.col32.nbytes+self.offsets.nbytes+self.scratch.nbytes+self.signal.nbytes+self.vectors.nbytes

def plan(variant):
    # Coarse precision and tolerance fixed before held. A second FP64
    # polishing stage is allowed only on exact residual, within total cap.
    if variant=='fused64':return ((64,96,1e-14),(64,64,1e-14),(64,64,1e-14))
    if variant=='stage64_1':return ((64,48,5e-6),(64,64,None),(64,64,None))
    if variant=='stage64':return ((64,48,5e-6),(64,48,5e-6),(64,64,None),(64,64,None))
    if variant=='mixed1':return ((32,48,5e-6),(64,64,None),(64,64,None))
    if variant=='mixed2':return ((32,48,5e-6),(32,48,5e-6),(64,64,None),(64,64,None))
    raise ValueError('unknown fixed candidate variant')

def candidate(l,y,variant='mixed1',work=WORK,stats=None,total_limit=TOTAL_ITER):
    stats=Counter()if stats is None else stats;require(type(l)is Layout and type(y)is np.ndarray and y.dtype==np.int64 and y.shape==(l.width,)and np.max(np.abs(y),initial=0)<=2*l.n*Q and variant in VARIANTS and type(total_limit)is int and 1<=total_limit<=TOTAL_ITER,'bounded exact fused candidate');stats['attempts']+=1;t=perf_counter_ns();spent=0;restarts=0
    try:
        if len(l.keys)==1:
            need=8*(24*l.width+24*l.r+12*l.q+16*l.width)+65536;require(type(work)is int and need<=work<=WORK,'known singleton work cap');stats['work_peak']=max(stats['work_peak'],need)
            v=l.adjoint_int(y).reshape(-1,2);num=np.column_stack((2*v[:,0]-v[:,1],2*v[:,1]-v[:,0]));den=3*l.width;require(not (num%den).any(),'nonintegral singleton residual');x=(num//den).ravel();stats['direct_singleton']+=1;require(np.max(np.abs(x),initial=0)<=Q and np.array_equal(l.forward_int(x),y),'exact singleton refused');stats['exact']+=1;return x
        seq=plan(variant);ops={i:FusedStage(l,i)for i in set(p for p,_,_ in seq)};need=sum(o.work()for o in ops.values());require(type(work)is int and need<=work<=WORK,'known staged work cap incl both operators');stats['work_peak']=max(stats['work_peak'],need);stats['array_resident_peak']=max(stats['array_resident_peak'],sum(o.resident_arrays()for o in ops.values()));x=np.zeros(l.r,dtype=np.int64);d=y.copy()
        for phase,(precision,limit,tol)in enumerate(seq):
            if not d.any():break
            require(spent<total_limit,'cumulative iteration limit');scale=Q if variant=='fused64'and phase==0 else max(1,int(np.max(np.abs(d),initial=0)));cap=min(total_limit-spent,limit);tol=max(1e-14,min(1e-3,.025/scale))if tol is None else tol
            restarts+=int(phase>0)
            try:v,it=ops[precision].solve(d,scale,cap,tol)
            except StageFailure as e:spent+=e.iterations;stats['iter'+str(precision)]+=e.iterations;stats['native_stage_refused']+=1;raise
            spent+=it;stats['iter'+str(precision)]+=it;stats['stage_limit_hits']+=int(it==cap);stats['stages']+=1
            require(np.max(np.abs(v),initial=0)<=2*Q/scale,'bounded defect coordinate');delta=np.rint(v.astype(float)*scale).astype(np.int64);proposed=x+delta;x=np.clip(proposed,-Q,Q);stats['projected_coords']+=int(np.sum(proposed!=x));nd=y-l.forward_int(x);old=int(np.max(np.abs(d),initial=0));new=int(np.max(np.abs(nd),initial=0));stats['max_input_defect']=max(stats['max_input_defect'],old);stats['max_poststage_defect']=max(stats['max_poststage_defect'],new);d=nd
            if new>=old and new>0:stats['noncontracting_stage']+=1
        require(not d.any()and np.max(np.abs(x),initial=0)<=Q and np.array_equal(l.forward_int(x),y),'exact fused forward certificate refused');stats['exact']+=1;return x
    except (ValueError,TypeError,np.linalg.LinAlgError,OverflowError):stats['refused']+=1;raise
    finally:stats['iterations']+=spent;stats['max_total_iterations']=max(stats['max_total_iterations'],spent);stats['restarts']+=restarts;stats['solve_ns']+=perf_counter_ns()-t
