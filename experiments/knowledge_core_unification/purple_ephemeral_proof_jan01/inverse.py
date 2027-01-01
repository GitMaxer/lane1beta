"""Native exact defect *candidate*; independently prove Bx=y in Python.
No source/authority replacement, no approximate accepted field.
"""
from time import perf_counter_ns
import numpy as np
from ..hkb.contract import require
from ..purple_integer_residual_jan01.decoder import Q,work_model
from ..purple_packed_factor_jan01.factor import Packed,solve
from ..purple_packed_factor_jan01.inverse import Checked as PriorChecked,MAX_DEFECT
from ..purple_stream_walsh_jan01.kernel import Kernel
from .ticket import _PROOF
class Candidate:
    def __init__(self,f,cache,ticket):self.f=f;self.cache=cache;self.ticket=ticket
    def __matmul__(self,raw):
        f=self.f;l=f.layout;t=perf_counter_ns();s=self.cache.stats;s['stream_attempts']+=1
        try:
            require(type(f)is Packed and f.intact()and np.asarray(raw).shape==(l.width,)and np.isfinite(raw).all(),'current packed geometry candidate');y=np.rint(np.asarray(raw)*np.sqrt(l.width)*Q);require(np.max(np.abs(y),initial=0)<=2*l.n*Q,'exact lattice spectrum range');y=y.astype(np.int64);restored=y.astype(float)/(Q*np.sqrt(l.width));tol=8*np.finfo(float).eps*max(1.,float(np.max(np.abs(raw),initial=0)));require(np.max(np.abs(restored-raw),initial=0)<=tol,'noninteger spectrum refused')
            k=Kernel(l);s['stream_marshal_ns']+=k.marshal_ns;s['stream_work_peak']=max(s['stream_work_peak'],k.work());work=max(work_model(l),self.cache.manager.active_work)+k.work();require(work<=self.cache.work,'combined native candidate + existing known geometry workspace');s['stream_combined_work_peak']=max(s['stream_combined_work_peak'],work)
            def adjoint(v):
                q=perf_counter_ns();r=k.adjoint(v);s['stream_adjoint_calls']+=1;s['stream_adjoint_ns']+=perf_counter_ns()-q;return r
            def forward(v):
                q=perf_counter_ns();r=k.forward(v);s['stream_forward_calls']+=1;s['stream_forward_ns']+=perf_counter_ns()-q;return r
            if f.direct:
                v=adjoint(y).reshape(-1,2);num=np.column_stack((2*v[:,0]-v[:,1],2*v[:,1]-v[:,0]));den=3*l.width;require(not (num%den).any(),'nonintegral singleton residual');x=(num//den).ravel();s['direct_solves']+=1;require(np.max(np.abs(x),initial=0)<=Q,'direct integer grid bounds')
            else:
                x=np.zeros(l.r,dtype=np.int64);d=y.copy();steps=0
                for i in range(MAX_DEFECT+1):
                    if not d.any():break
                    scale=Q if i==0 else max(1,int(np.max(np.abs(d),initial=0)));rhs=np.ascontiguousarray(adjoint(d).astype(float)/(l.width*scale));s['triangular_attempts']+=1;s['defect_attempts']+=int(i>0);v=solve(f,rhs);s['triangular_solves']+=1;steps+=int(i>0);require(np.max(np.abs(v),initial=0)<=2*Q/scale,'bounded packed candidate delta');delta=np.rint(v*scale).astype(np.int64);proposed=x+delta;x=np.clip(proposed,-Q,Q);s['projected_coords']+=int(np.sum(proposed!=x));d=y-forward(x)
                s['defect_steps']+=steps;s['max_defect_steps']=max(s['max_defect_steps'],steps);require(not d.any()and np.max(np.abs(x),initial=0)<=Q,'native residual candidate refused')
            # This independent original implementation remains mandatory even
            # when native residual claims exact. No native-only admission.
            p=perf_counter_ns();require(np.array_equal(l.forward_int(x),y),'independent Python exact lattice proof refused');s['stream_independent_proof_ns']+=perf_counter_ns()-p;s['stream_independent_proofs']+=1;self.ticket.issue(_PROOF,l,x,y,k.work()) if self.ticket.cut is not None and not self.ticket.spent else s.update({'ticket_issue_skipped':1});s['verified_integer']+=1;s['fp'+str(f.precision)+'_exact']+=1;s['stream_exact']+=1;return x.astype(float)/Q
        except (ValueError,TypeError,AttributeError,OSError,np.linalg.LinAlgError,OverflowError):s['stream_candidate_refused']+=1;raise
        finally:s['stream_solve_ns']+=perf_counter_ns()-t
class Checked:
    def __init__(self,f,cache,ticket):self.f=f;self.cache=cache;self.ticket=ticket
    def __matmul__(self,raw):
        try:
            self.cache.manager.guard();require(self.ticket.scope==self.cache.manager.calls and self.ticket.nonce==self.cache.manager.ticket_nonce,'expired paired proof scope')
        except (ValueError,TypeError,AttributeError):self.ticket.clear();raise
        try:return Candidate(self.f,self.cache,self.ticket)@raw
        except (ValueError,TypeError,AttributeError,OSError,np.linalg.LinAlgError,OverflowError):
            self.ticket.clear();self.cache.stats['stream_python_fallback']+=1;t=perf_counter_ns()
            try:return PriorChecked(self.f,self.cache)@raw
            finally:self.cache.stats['stream_python_fallback_ns']+=perf_counter_ns()-t
