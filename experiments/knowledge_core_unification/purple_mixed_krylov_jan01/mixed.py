"""Staged exact integer defect rescaling; optional native FP32 candidate.
No approximate residual or rounded result can be an admitted fact. Current
issued rank/source guards remain in the detached caller.
"""
from collections import Counter
from pathlib import Path
from time import perf_counter_ns
from hashlib import sha256
import ctypes,os
import numpy as np
from ..hkb.contract import require
from ..purple_integer_residual_jan01.decoder import Layout,Q
from ..purple_krylov_residual_jan01.native import NativeOperator
from ..purple_krylov_residual_jan01.solver import Operator,WORK
TOTAL_ITER=144;COARSE_ITER=48;FINAL_ITER=64;COARSE_TOL=5e-6
_LIB=None;_META={}
def load32():
    global _LIB
    if _LIB is None:
        t=perf_counter_ns();p=os.environ.get('PURPLE_MIXED_LIB');require(type(p)is str and Path(p).is_file(),'explicit trusted mixed native library required');d=ctypes.CDLL(p);d.purple_normal32.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*3+[ctypes.c_void_p]*2;d.purple_normal32.restype=ctypes.c_int;_LIB=d;_META.update(load_ns=perf_counter_ns()-t,library_bytes=Path(p).stat().st_size,library_sha256=sha256(Path(p).read_bytes()).hexdigest())
    return _LIB
def status():return dict(_META)
class Native32(Operator):
    def __init__(self,l):
        super().__init__(l);self.lib=load32();self.s=np.ascontiguousarray(self.s,dtype=np.int8);self.col32=np.ascontiguousarray(self.ci,dtype=np.int32);self.offsets=np.array([0,*np.cumsum([len(x)for x in l.cols()])],dtype=np.int32);self.scratch=np.empty(self.s.shape,dtype=np.float32);self.signal=np.empty(l.width,dtype=np.float32)
        require(self.s.shape==(len(l.keys),l.width)and self.offsets.shape==(len(l.keys)+1,)and len(self.col32)==l.q and all(len(set(c))==len(c)for c in l.cols()),'native canonical FP32 geometry buffers')
    def normal(self,x):
        require(type(x)is np.ndarray and x.dtype==np.float32 and x.shape==(self.l.r,)and x.flags.c_contiguous,'native FP32 candidate shape');out=np.empty_like(x);code=self.lib.purple_normal32(out.ctypes.data,x.ctypes.data,self.s.ctypes.data,self.offsets.ctypes.data,self.col32.ctypes.data,len(self.l.keys),self.l.width,self.l.r,self.scratch.ctypes.data,self.signal.ctypes.data);require(code==0,'native FP32 normal refused');return out
    def resident_arrays(self):return super().resident_arrays()+self.col32.nbytes+self.offsets.nbytes+self.scratch.nbytes+self.signal.nbytes

def precond(v):
    r=v.reshape(-1,2);z=np.empty_like(r);z[:,0]=(2*r[:,0]-r[:,1])/3;z[:,1]=(2*r[:,1]-r[:,0])/3;return z.ravel()
def dot(a,b):
    # Float64 scalar reduction reduces roundoff; FP32 candidate vectors and
    # FWHT remain FP32. Neither scalar nor vector residual is proof.
    return float(np.sum(a.astype(np.float64)*b.astype(np.float64)))
def stage(op,y,scale,limit,tol,dtype,stats):
    require(type(scale)is int and scale>0 and type(limit)is int and limit>0 and tol>0,'bounded stage');b=np.asarray(op.adjoint(y.astype(float)/scale)/op.l.width,dtype=dtype);x=np.zeros(op.l.r,dtype=dtype);r=b.copy();z=precond(r);p=z.copy();rz=dot(r,z);target=tol*max(1.,float(np.max(np.abs(b),initial=0)));it=0
    if np.max(np.abs(r),initial=0)<=target:return x,0
    for it in range(1,limit+1):
        ap=op.normal(p);den=dot(p,ap);require(np.isfinite(den)and den>0 and np.isfinite(rz)and rz>0,'nonpositive candidate direction');alpha=rz/den;x+=alpha*p;r-=alpha*ap
        if np.max(np.abs(r),initial=0)<=target:break
        z=precond(r);new=dot(r,z);require(np.isfinite(new)and new>0,'candidate residual breakdown');p=z+(new/rz)*p;rz=new
    require(np.isfinite(x).all(),'nonfinite staged candidate');return x,it

def staged_candidate(l,y,mode='mixed',work=WORK,stats=None,total_limit=TOTAL_ITER):
    """Produce exact Bx=y candidate, no rank/source admission here."""
    stats=Counter()if stats is None else stats;require(type(l)is Layout and type(y)is np.ndarray and y.dtype==np.int64 and y.shape==(l.width,)and np.max(np.abs(y),initial=0)<=2*l.n*Q and mode in('mixed','staged64')and type(total_limit)is int and 1<=total_limit<=TOTAL_ITER,'bounded exact staged candidate');stats['attempts']+=1;t=perf_counter_ns();spent=0;restarts=0
    try:
        if len(l.keys)==1:
            v=l.adjoint_int(y).reshape(-1,2);num=np.column_stack((2*v[:,0]-v[:,1],2*v[:,1]-v[:,0]));den=3*l.width;require(not (num%den).any(),'nonintegral singleton residual');x=(num//den).ravel();stats['direct_singleton']+=1;require(np.max(np.abs(x),initial=0)<=Q and np.array_equal(l.forward_int(x),y),'exact singleton refused');stats['exact']+=1;return x
        coarse=Native32(l)if mode=='mixed'else NativeOperator(l);final=NativeOperator(l)if mode=='mixed'else coarse;need=coarse.work()+final.work() if mode=='mixed'else coarse.work();require(type(work)is int and need<=work<=WORK,'known staged work cap incl both operators');stats['work_peak']=max(stats['work_peak'],need);stats['array_resident_peak']=max(stats['array_resident_peak'],coarse.resident_arrays()+(final.resident_arrays()if mode=='mixed'else 0));dtype=np.float32 if mode=='mixed'else np.float64;x=np.zeros(l.r,dtype=np.int64);d=y.copy()
        for phase in range(4):
            if not d.any():break
            require(spent<total_limit,'cumulative iteration limit');scale=max(1,int(np.max(np.abs(d),initial=0)));is_coarse=phase<2;op=coarse if is_coarse else final;dt=dtype if is_coarse else np.float64
            # Coarse relative residual threshold is a speed hint. Final
            # threshold is looser when rescaled integer residual is small,
            # exact forward verification still decides acceptance.
            tol=COARSE_TOL if is_coarse else max(1e-14,min(1e-3,.025/scale));cap=min(total_limit-spent,COARSE_ITER if is_coarse else FINAL_ITER)
            v,it=stage(op,d,scale,cap,tol,dt,stats);spent+=it;stats['iter32'if dt==np.float32 else'iter64']+=it;stats['stage_limit_hits']+=int(it==cap);stats['stages']+=1;restarts+=int(phase>0)
            # Projection only for intermediate candidates, never acceptance;
            # exact integer residual changes the next solve, not raw source.
            require(np.max(np.abs(v),initial=0)<=2*Q/scale,'bounded defect coordinate');delta=np.rint(v.astype(float)*scale).astype(np.int64);candidate=x+delta;projected=np.clip(candidate,-Q,Q);stats['projected_coords']+=int(np.sum(candidate!=projected));x=projected;nd=y-l.forward_int(x);old=int(np.max(np.abs(d),initial=0));new=int(np.max(np.abs(nd),initial=0));stats['max_initial_defect']=max(stats['max_initial_defect'],old);stats['max_final_defect']=max(stats['max_final_defect'],new);d=nd
            if new>=old and new>0:stats['noncontracting_stage']+=1
        require(not d.any()and np.max(np.abs(x),initial=0)<=Q and np.array_equal(l.forward_int(x),y),'exact staged forward certificate refused');stats['exact']+=1;return x
    except (ValueError,TypeError,np.linalg.LinAlgError,OverflowError):stats['refused']+=1;raise
    finally:stats['iterations']+=spent;stats['max_total_iterations']=max(stats['max_total_iterations'],spent);stats['restarts']+=restarts;stats['solve_ns']+=perf_counter_ns()-t
