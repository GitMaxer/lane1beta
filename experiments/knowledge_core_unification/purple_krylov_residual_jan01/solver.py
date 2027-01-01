"""Matrix-free residual candidates; integer verification, never answer fitting.
No Gram, QR, pair spectra, inverse or numeric content retained. The candidate
alone is not a rank certificate: public read admission additionally requires
current independently rank-qualified issued M and exact source proof.
"""
from collections import Counter
from time import perf_counter_ns
import numpy as np
from ..hkb.contract import require
from ..purple_integer_residual_jan01.decoder import Layout,Q
from ..purple_compact_walsh_jan01.walsh import fwht
MAX_ITER=96;WORK=32<<20
class Operator:
    def __init__(self,l):
        require(type(l)is Layout and l.width in (256,512)and 0<l.r<=l.width,'matrix-free layout');self.l=l;self.s=l.signs();c=l.cols();self.ri=np.repeat(np.arange(len(c)),[len(x)for x in c]);self.ci=np.concatenate(c);require(len(self.ri)==len(self.ci)==l.q and np.all(self.ci<l.width),'exact Walsh column shape')
    def forward(self,x):
        l=self.l;require(x.shape==(l.r,),'matrix-free coordinate shape');v=x.reshape(-1,2);raw=np.column_stack((v,-v.sum(axis=1))).ravel();scatter=np.zeros(self.s.shape,dtype=float);scatter[self.ri,self.ci]=raw;return np.sum(fwht(scatter)*self.s,axis=0)
    def adjoint(self,y):
        require(y.shape==(self.l.width,),'matrix-free spectrum shape');z=fwht(y[None,:]*self.s);raw=z[self.ri,self.ci].reshape(-1,3);return (raw[:,:2]-raw[:,2:]).ravel()
    def normal(self,x):return self.adjoint(self.forward(x))/self.l.width
    def resident_arrays(self):return self.s.nbytes+self.ri.nbytes+self.ci.nbytes
    def work(self):
        # Conservative actual known float/int arrays; FWHT copies, scatter,
        # signs/products, PCG vectors, exact integer acceptance and defects.
        l=self.l;return 8*(24*len(l.keys)*l.width+24*l.r+12*l.q+16*l.width)+65536

def precondition(r):
    # Within each triplet signed Walsh columns are orthogonal; normalized
    # projected G0=[[2,1],[1,2]]. Exact analytic inverse, no source values.
    v=r.reshape(-1,2);return (np.column_stack((2*v[:,0]-v[:,1],2*v[:,1]-v[:,0]))/3.).ravel()

def pcg(op,y,scale,limit,stats):
    require(type(limit)is int and 1<=limit<=MAX_ITER and type(scale)is int and scale>0,'bounded candidate iteration')
    b=op.adjoint(y.astype(float)/scale)/op.l.width;x=np.zeros(op.l.r);r=b.copy();z=precondition(r);p=z.copy();rz=float(r@z);norm=float(np.max(np.abs(b),initial=0));tol=1e-14*max(1.,norm)
    if norm<=tol:return x,0
    for it in range(1,limit+1):
        ap=op.normal(p);den=float(p@ap);require(np.isfinite(den)and den>0 and np.isfinite(rz)and rz>0,'Krylov direction breakdown');alpha=rz/den;x+=alpha*p;r-=alpha*ap
        # Recursive residual is only an iteration hint, not certification.
        if np.max(np.abs(r),initial=0)<=tol:break
        z=precondition(r);new=float(r@z);require(np.isfinite(new)and new>0,'Krylov residual breakdown');p=z+(new/rz)*p;rz=new
    stats['iterations']+=it;stats['max_iterations']=max(stats['max_iterations'],it);stats['limit_reached']+=int(it==limit)
    require(np.isfinite(x).all(),'nonfinite candidate');return x,it

def integer_candidate(l,y,limit=MAX_ITER,work=WORK,stats=None,kernel='numpy'):
    """Produce a candidate ONLY; exact Bx=y plus bounds, not uniqueness."""
    stats=Counter()if stats is None else stats;require(type(y)is np.ndarray and y.dtype==np.int64 and y.shape==(l.width,)and np.max(np.abs(y),initial=0)<=2*l.n*Q,'exact input lattice');require(kernel in('numpy','native'),'explicit kernel');
    if kernel=='native':
        from .native import NativeOperator
        op=NativeOperator(l)
    else:op=Operator(l)
    need=op.work();require(type(work)is int and need<=work<=WORK,'matrix-free workspace');stats['work_peak']=max(stats['work_peak'],need);stats['array_resident_peak']=max(stats['array_resident_peak'],op.resident_arrays());stats['attempts']+=1;t=perf_counter_ns()
    try:
        if len(l.keys)==1:
            v=l.adjoint_int(y).reshape(-1,2);num=np.column_stack((2*v[:,0]-v[:,1],2*v[:,1]-v[:,0]));den=3*l.width;require(not (num%den).any(),'nonintegral singleton residual');x=(num//den).ravel();stats['direct_singleton']+=1
        else:
            v,_=pcg(op,y,Q,limit,stats);require(np.max(np.abs(v),initial=0)<=2.,'candidate coordinate range');x=np.rint(v*Q).astype(np.int64)
        require(np.max(np.abs(x),initial=0)<=Q,'candidate grid bounds');d=y-l.forward_int(x);steps=0
        while d.any()and steps<2 and len(l.keys)>1:
            # Defect scale follows exact residual, not source raw values.
            # A bounded second solve can correct a few rounded grid words.
            scale=max(1,int(np.max(np.abs(d),initial=0)));v,_=pcg(op,d,scale,limit,stats);require(np.max(np.abs(v),initial=0)<=2*Q/scale,'defect coordinate bounds');delta=np.rint(v*scale).astype(np.int64);x=x+delta;require(np.max(np.abs(x),initial=0)<=Q,'defect grid bounds');d=y-l.forward_int(x);steps+=1
        stats['defect_steps']+=steps;require(not d.any(),'exact integer forward certificate refused');stats['exact']+=1;return x
    except (ValueError,TypeError,np.linalg.LinAlgError,OverflowError):stats['refused']+=1;raise
    finally:stats['solve_ns']+=perf_counter_ns()-t
