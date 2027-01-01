"""Packed candidate with bounded exact signed integer defect corrections."""
from time import perf_counter_ns
import numpy as np
from ..hkb.contract import require
from ..purple_integer_residual_jan01.decoder import Q,Inverse,work_model
from .factor import Packed,solve
MAX_DEFECT=2
class Candidate:
    def __init__(self,f,cache):self.f=f;self.cache=cache
    def __matmul__(self,raw):
        f=self.f;l=f.layout;t=perf_counter_ns();s=self.cache.stats;s['solve_attempts']+=1;s['fp'+str(f.precision)+'_attempts']+=1
        try:
            require(type(f)is Packed and f.intact()and np.asarray(raw).shape==(l.width,)and np.isfinite(raw).all(),'current packed geometry candidate');y=np.rint(np.asarray(raw)*np.sqrt(l.width)*Q);require(np.max(np.abs(y),initial=0)<=2*l.n*Q,'exact lattice spectrum range');y=y.astype(np.int64);restored=y.astype(float)/(Q*np.sqrt(l.width));tol=8*np.finfo(float).eps*max(1.,float(np.max(np.abs(raw),initial=0)));require(np.max(np.abs(restored-raw),initial=0)<=tol,'noninteger spectrum refused')
            if f.direct:
                v=l.adjoint_int(y).reshape(-1,2);num=np.column_stack((2*v[:,0]-v[:,1],2*v[:,1]-v[:,0]));den=3*l.width;require(not (num%den).any(),'nonintegral singleton residual');x=(num//den).ravel();s['direct_solves']+=1;require(np.max(np.abs(x),initial=0)<=Q and np.array_equal(l.forward_int(x),y),'exact direct candidate refused')
            else:
                x=np.zeros(l.r,dtype=np.int64);d=y.copy();steps=0
                for i in range(MAX_DEFECT+1):
                    if not d.any():break
                    scale=Q if i==0 else max(1,int(np.max(np.abs(d),initial=0)));rhs=np.ascontiguousarray(l.adjoint_int(d).astype(float)/(l.width*scale));s['triangular_attempts']+=1;s['defect_attempts']+=int(i>0);v=solve(f,rhs);s['triangular_solves']+=1;steps+=int(i>0);require(np.max(np.abs(v),initial=0)<=2*Q/scale,'bounded packed candidate delta');delta=np.rint(v*scale).astype(np.int64);proposed=x+delta;x=np.clip(proposed,-Q,Q);s['projected_coords']+=int(np.sum(proposed!=x));d=y-l.forward_int(x)
                s['defect_steps']+=steps;s['max_defect_steps']=max(s['max_defect_steps'],steps);require(not d.any()and np.max(np.abs(x),initial=0)<=Q and np.array_equal(l.forward_int(x),y),'exact packed lattice proof refused')
            s['verified_integer']+=1;s['fp'+str(f.precision)+'_exact']+=1;return x.astype(float)/Q
        except (ValueError,TypeError,AttributeError,OSError,np.linalg.LinAlgError,OverflowError):s['candidate_refused']+=1;raise
        finally:s['solve_ns']+=perf_counter_ns()-t
class Checked:
    def __init__(self,f,cache):self.f=f;self.cache=cache
    def __matmul__(self,raw):
        try:return Candidate(self.f,self.cache)@raw
        except (ValueError,TypeError,AttributeError,OSError,np.linalg.LinAlgError,OverflowError):
            c=self.cache;c.manager.guard();l=self.f.layout;need=2*work_model(l);require(need<=c.work,'explicit FP64 fallback combined work');t=perf_counter_ns();c.stats['fp64_fallback']+=1;c.stats['fallback_work_peak']=max(c.stats['fallback_work_peak'],need);f,b,G=c.full_current(l);c.replace_fp64(l.signature,f,b,G);c.stats['fallback_ns']+=perf_counter_ns()-t;return Inverse(f,c)@raw
