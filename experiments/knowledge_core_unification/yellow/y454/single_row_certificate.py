"""One actual FIT read row: exact old-nullspace margin feasibility certificate.
Detached algebra, no live tensor edit or held-prompt fit. Full-vocab lower
bound and target-column-only minimal update are distinct.
"""
from dataclasses import dataclass
import math
import numpy as np


def score_projection(scores,target,margin):
    """Euclidean projection onto full-vocab target-margin polyhedron.

    If new target score is t, each other score projects to min(s_j,t-m).
    Sorted active competitor bounds give exact real minimizer; numeric checks
    required when applying a represented candidate.
    """
    s=np.asarray(scores,dtype='f8')
    if s.ndim!=1 or len(s)<2 or not np.isfinite(s).all() or type(target) is not int or not 0<=target<len(s) or not math.isfinite(margin) or margin<=0:raise ValueError('finite full vocabulary scoring target')
    indices=np.delete(np.arange(len(s)),target);bounds=np.sort(s[indices]+margin)[::-1]
    t=float(s[target]);total=t
    for k,b in enumerate(bounds,1):
        if b<=t:break
        total+=float(b);t=total/(k+1)
    out=s.copy();out[target]=t;out[indices]=np.minimum(s[indices],t-margin)
    return out-s


@dataclass(frozen=True)
class Certificate:
    status:str
    protected_rank:int
    singular:tuple[float,...]
    row_norm:float
    null_norm:float
    baseline_margin:float
    hard_competitor:int
    deficit:float
    global_min_norm:float|None
    target_only_min_norm:float|None
    represented_norm:float|None
    represented_margin:float|None
    protected_drift:float|None
    target_column:np.ndarray|None


def certificate(w,protected,row,target,*,margin=.1,guard=.001,max_norm=1.,rtol=1.e-12,tol=1.e-8,old_tol=1.e-7):
    """Current W and actual final decoder_input rows, fixed geometry.

    No normalization, no independent CAL claim. Full-V theoretical lower bound
    is exact in reals for a single row; only its target-column-only solution
    can be returned for read-only native experiment after represented checks.
    """
    W=np.asarray(w);A=np.asarray(protected,dtype='f8');x=np.asarray(row,dtype='f8')
    if W.ndim!=2 or W.dtype not in (np.float32,np.float64) or A.ndim!=2 or x.shape!=(W.shape[0],) or A.shape[1]!=W.shape[0] or not np.isfinite(W).all() or not np.isfinite(A).all() or not np.isfinite(x).all() or not A.size:raise ValueError('actual finite coordinate matrices')
    if type(target) is not int or not 0<=target<W.shape[1] or not all(math.isfinite(v) for v in (margin,guard,max_norm,rtol,tol,old_tol)) or margin<=0 or guard<0 or max_norm<0 or rtol<=0 or tol<=0 or old_tol<=0:raise ValueError('bounded positive margin and norm policy')
    _,s,Vh=np.linalg.svd(A,full_matrices=False);rank=int(np.sum(s>s[0]*rtol));Q=Vh[:rank];z=x-(x@Q.T)@Q;zn=float(np.linalg.norm(z));xn=float(np.linalg.norm(x));floor=max(xn,float(s[0]),1.e-100)*rtol
    scores=np.concatenate([x@W[:,i:i+4096].astype('f8') for i in range(0,W.shape[1],4096)])
    comp=scores.copy();comp[target]=-np.inf;j=int(np.argmax(comp));base=float(scores[target]-scores[j]);deficit=max(0.,margin+guard-base)
    def out(status,gmin=None,tmin=None,rnorm=None,rmargin=None,drift=None,col=None):
        if col is not None:col.setflags(write=False)
        return Certificate(status,rank,tuple(map(float,s)),xn,zn,base,j,deficit,gmin,tmin,rnorm,rmargin,drift,col)
    if zn<=floor:
        return out('global_infeasible_at_resolved_rank' if base<margin-tol else 'no_update_already_margin',0. if base>=margin-tol else None,0. if base>=margin-tol else None)
    # All-column exact single-row lower bound under fixed old scores, using
    # the requested margin (not stronger guard). Target-only candidate uses
    # guard to survive representation rounding.
    ds=score_projection(scores,target,margin);gmin=float(np.linalg.norm(ds)/zn);tmin=deficit/zn
    if gmin>max_norm+tol:return out('global_minimum_norm_exceeds_budget',gmin,tmin)
    if tmin>max_norm+tol:return out('target_only_minimum_norm_exceeds_budget',gmin,tmin)
    old=W[:,target].astype('f8');candidate=(old+deficit*z/(zn*zn)).astype(W.dtype);delta=candidate.astype('f8')-old
    rnorm=float(np.linalg.norm(delta));rmargin=base+float(x@delta);drift=float(np.max(abs(A@delta),initial=0.))
    if rnorm>max_norm+tol or rmargin<margin-tol or drift>old_tol:return out('represented_candidate_refused',gmin,tmin,rnorm,rmargin,drift)
    return out('fit_only_candidate',gmin,tmin,rnorm,rmargin,drift,candidate)


@dataclass(frozen=True)
class AbsoluteBudget:
    status:str
    protected_rank:int
    null_norm:float
    baseline_margin:float
    current_total_norm:float
    minimum_total_norm:float|None
    represented_total_norm:float|None
    incremental_norm:float|None
    represented_margin:float|None
    protected_drift:float|None
    target_column:np.ndarray|None


def absolute_budget_certificate(w,base,protected,row,target,*,margin=.1,guard=.001,cap=1.,rtol=1.e-12,tol=1.e-8,old_tol=1.e-7):
    """Different objective: smallest total displacement from base A, not P.

    Other columns fixed. Subject to protecting current P logits and the new
    margin only. May remove previous unprotected updates: diagnostic, not an
    automatic replacement for incremental minimum or a causal reroute.
    """
    W=np.asarray(w);base=np.asarray(base);A=np.asarray(protected,dtype='f8');x=np.asarray(row,dtype='f8')
    if W.ndim!=2 or W.dtype not in (np.float32,np.float64) or W.shape!=base.shape or W.dtype!=base.dtype or x.shape!=(W.shape[0],) or A.ndim!=2 or A.shape[1]!=W.shape[0] or not A.size or not all(np.isfinite(v).all() for v in (W,base,A,x)) or type(target) is not int or not 0<=target<W.shape[1]:raise ValueError('actual paired coordinate matrices')
    if not all(math.isfinite(v) for v in (margin,guard,cap,rtol,tol,old_tol)) or margin<=0 or guard<0 or cap<0 or rtol<=0 or tol<=0 or old_tol<=0:raise ValueError('finite positive budget policy')
    _,s,Vh=np.linalg.svd(A,full_matrices=False);rank=int(np.sum(s>s[0]*rtol));Q=Vh[:rank];z=x-(x@Q.T)@Q;zn=float(np.linalg.norm(z));floor=max(float(np.linalg.norm(x)),float(s[0]),1.e-100)*rtol
    scores=[];other2=0.
    for i in range(0,W.shape[1],4096):
        Wb=W[:,i:i+4096].astype('f8');d=Wb-base[:,i:i+4096].astype('f8');scores.append(x@Wb)
        if i<=target<i+d.shape[1]:d[:,target-i]=0.
        other2+=float(np.sum(d*d))
    scores=np.concatenate(scores);comp=scores.copy();comp[target]=-np.inf;base_margin=float(scores[target]-comp.max());deficit=margin+guard-base_margin
    old=W[:,target].astype('f8');orig=base[:,target].astype('f8');c=old-orig;cp=(c@Q.T)@Q;cn=c-cp;current=math.sqrt(other2+float(c@c))
    def out(status,minimum=None,represented=None,increment=None,rm=None,drift=None,col=None):
        if col is not None:col.setflags(write=False)
        return AbsoluteBudget(status,rank,zn,base_margin,current,minimum,represented,increment,rm,drift,col)
    if zn<=floor:
        if base_margin<margin-tol:return out('global_infeasible_at_resolved_rank')
        delta=-cn;mu=0.
    else:
        mu=max(0.,(deficit+float(z@cn))/(zn*zn));delta=-cn+mu*z
    theoretical=math.sqrt(other2+float(cp@cp)+mu*mu*zn*zn)
    if theoretical>cap+tol:return out('target_only_minimum_total_exceeds_cap',theoretical)
    candidate=(old+delta).astype(W.dtype);represented=candidate.astype('f8')-old;total=math.sqrt(other2+float((candidate.astype('f8')-orig)@(candidate.astype('f8')-orig)));increment=float(np.linalg.norm(represented));rm=base_margin+float(x@represented);drift=float(np.max(abs(A@represented),initial=0.))
    if total>cap+tol or rm<margin-tol or drift>old_tol:return out('represented_candidate_refused',theoretical,total,increment,rm,drift)
    return out('fit_only_absolute_budget_candidate',theoretical,total,increment,rm,drift,candidate)


def absolute_full_budget_bound(w,base,protected,row,target,*,margin=.1,cap=1.,rtol=1.e-12,tol=1.e-8):
    """Global one-row min total-from-A bound under exact current old scores.

    No candidate returned: this discards all prior unprotected null updates
    except what is needed for the one row and cannot establish multi-skill
    preservation. Exact real formula, numerically evaluated at declared rank.
    """
    W=np.asarray(w);base=np.asarray(base);A=np.asarray(protected,dtype='f8');x=np.asarray(row,dtype='f8')
    if W.ndim!=2 or W.dtype not in (np.float32,np.float64) or W.shape!=base.shape or W.dtype!=base.dtype or x.shape!=(W.shape[0],) or A.ndim!=2 or A.shape[1]!=W.shape[0] or not A.size or not all(np.isfinite(v).all() for v in (W,base,A,x)) or type(target) is not int or not 0<=target<W.shape[1]:raise ValueError('actual paired coordinate matrices')
    if not all(math.isfinite(v) for v in (margin,cap,rtol,tol)) or margin<=0 or cap<0 or rtol<=0 or tol<=0:raise ValueError('finite positive budget policy')
    _,s,Vh=np.linalg.svd(A,full_matrices=False);rank=int(np.sum(s>s[0]*rtol));Q=Vh[:rank];proj=x@Q.T;z=x-proj@Q;zn=float(np.linalg.norm(z));floor=max(float(np.linalg.norm(x)),float(s[0]),1.e-100)*rtol
    scores=[];parallel2=0.
    for i in range(0,W.shape[1],4096):
        a=base[:,i:i+4096].astype('f8');p=W[:,i:i+4096].astype('f8');c=Q@(p-a);parallel2+=float(np.sum(c*c));scores.append(x@a+proj@c)
    s0=np.concatenate(scores);ds=score_projection(s0,target,margin);score_norm=float(np.linalg.norm(ds))
    if zn<=floor and score_norm>tol:return dict(status='global_infeasible_at_resolved_rank',rank=rank,null_norm=zn,minimum_total_norm=None,parallel_norm=math.sqrt(parallel2),score_norm=score_norm)
    minimum=math.sqrt(parallel2+(score_norm/zn)**2) if zn>floor else math.sqrt(parallel2)
    return dict(status='global_minimum_total_exceeds_cap' if minimum>cap+tol else 'one_row_global_total_bound_feasible',rank=rank,null_norm=zn,minimum_total_norm=minimum,parallel_norm=math.sqrt(parallel2),score_norm=score_norm)
