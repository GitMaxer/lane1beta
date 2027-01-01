"""Detached SLL actual-coordinate equalities and full-vocabulary margin study.

No network state edit, answer lookup, vocabulary masking, EOS override, or
encoder change. Inputs must be final native decoder_input(feature) rows
from actual frozen trajectories for native evidentiary use; synthetic tests
are explicitly fixtures. Solves only the projector under fixed local rows.
"""
from dataclasses import dataclass
from hashlib import sha256
from numbers import Real,Integral
import math
import numpy as np
from scipy.optimize import linprog,minimize,nnls


def _mat(a,shape2=None):
    a=np.asarray(a)
    if a.ndim!=2 or a.dtype not in (np.float32,np.float64) or not np.isfinite(a).all() or shape2 is not None and a.shape[1]!=shape2:raise ValueError('finite FP32/64 matrix in actual decoder coordinates')
    return a


def _sha(a):
    return sha256(repr((a.dtype.str,a.shape)).encode()+a.tobytes(order='C')).hexdigest()


def _real(x,lo,hi):
    if isinstance(x,(bool,np.bool_)) or not isinstance(x,Real) or not math.isfinite(x) or not lo<=x<=hi:raise ValueError('bounded finite scalar')
    return float(x)


def _rank(a,rtol,floor=0.):
    u,s,v=np.linalg.svd(a,full_matrices=False)
    cutoff=max(floor,float(s[0])*rtol if s.size else 0.)
    r=int(np.sum(s>cutoff))
    return u[:,:r],s[:r],v[:r],r,tuple(map(float,s))


def _pinv(a,rtol,floor=0.):
    u,s,v,r,all_s=_rank(a,rtol,floor)
    return (v.T/s)@u.T if r else np.zeros((a.shape[1],a.shape[0])),v,r,all_s


@dataclass(frozen=True)
class Equalities:
    status: str
    old_rank: int
    remaining_rank: int
    residual_old: float
    residual_new: float
    norm: float
    delta: np.ndarray | None


def project_equalities(w,old,new,requested_new,*,requested_old=None,rtol=1.e-12,tolerance=1.e-9,max_norm=1.e6):
    """Minimum Frobenius update for exact old/new score equalities (in reals).

    If requested_old omitted, old scores are fixed at W_base. If supplied,
    restore them first via old pseudoinverse. New solves only in old nullspace.
    Numerical rank and residuals explicitly certified; no symbolic FP claim.
    """
    w=_mat(w);a=_mat(old,w.shape[0]).astype('f8');x=_mat(new,w.shape[0]).astype('f8');t=_mat(requested_new,w.shape[1]).astype('f8')
    if t.shape[0]!=len(x):raise ValueError('new row count')
    rtol=_real(rtol,1.e-16,1.e-4);tolerance=_real(tolerance,0,1.);max_norm=_real(max_norm,0,1.e9)
    b=w.astype('f8');p,q,ra,_=_pinv(a,rtol);old_target=a@b if requested_old is None else _mat(requested_old,w.shape[1]).astype('f8')
    if old_target.shape!=(len(a),b.shape[1]):raise ValueError('old target row count')
    old_delta=p@(old_target-a@b);old_error=float(np.max(abs(a@(b+old_delta)-old_target),initial=0.))
    z=x-(x@q.T)@q;floor=max(float(np.linalg.norm(x,2)) if x.size else 0.,float(np.linalg.norm(a,2)) if a.size else 0.,1.e-100)*rtol;zp,_,rz,_=_pinv(z,rtol,floor);new_delta=zp@(t-x@(b+old_delta));delta=old_delta+new_delta
    old_error=max(old_error,float(np.max(abs(a@(b+delta)-old_target),initial=0.)));new_error=float(np.max(abs(x@(b+delta)-t),initial=0.));norm=float(np.linalg.norm(delta))
    if old_error>tolerance or new_error>tolerance:return Equalities('infeasible_at_rank_tolerance',ra,rz,old_error,new_error,norm,None)
    if norm>max_norm:return Equalities('minimum_norm_exceeds_budget',ra,rz,old_error,new_error,norm,None)
    delta.setflags(write=False);return Equalities('feasible',ra,rz,old_error,new_error,norm,delta)


@dataclass(frozen=True)
class Row:
    source: str
    group: str
    lineage: tuple[str,...]
    owner: str
    representation: str
    step: int
    target_token: int
    kind: str  # content, eos
    eventful: bool
    values: tuple[float,...]   # already decoder_input(feature), no normalization

    def __post_init__(self):
        for s in (self.source,self.group,self.owner,self.representation,*self.lineage):
            if not isinstance(s,str) or not s or len(s)>512:raise ValueError('explicit bounded source/owner/representation receipt')
        if not self.lineage or len(set(self.lineage))!=len(self.lineage) or isinstance(self.step,bool) or not isinstance(self.step,Integral) or self.step<0 or isinstance(self.target_token,bool) or not isinstance(self.target_token,Integral) or self.target_token<0 or self.kind not in ('content','eos') or type(self.eventful) is not bool:raise ValueError('explicit row receipt')
        v=np.asarray(self.values)
        if v.ndim!=1 or v.dtype.kind not in 'fiu' or not np.isfinite(v).all():raise ValueError('finite decoder row')
        object.__setattr__(self,'values',tuple(map(float,v)));object.__setattr__(self,'lineage',tuple(self.lineage))


def _panel(rows,owner,representation,width,ids,eos):
    rows=tuple(rows);source_groups={};sources=set();groups=set();lineage=set();seen=set()
    if len(rows)>256:raise ValueError('bounded projector panel')
    for r in rows:
        if type(r) is not Row or r.owner!=owner or r.representation!=representation or len(r.values)!=width or r.target_token not in ids or (r.target_token==eos)!=(r.kind=='eos') or (r.step==0 and r.kind=='eos'):
            raise ValueError('owner/representation/row/vocabulary or nonempty-EOS contract')
        if (r.source,r.step) in seen:raise ValueError('duplicate trajectory step')
        seen.add((r.source,r.step));old=source_groups.setdefault(r.source,(r.group,r.lineage))
        if old!=(r.group,r.lineage):raise ValueError('inconsistent same-source lineage')
        sources.add(r.source);groups.add(r.group);lineage.update(r.lineage)
    # Distinct source IDs must not reuse acquisition lineage/group even within
    # one cohort. Multiple teacher trajectory steps of one source are allowed.
    if len({v[0] for v in source_groups.values()})!=len(source_groups) or sum(len(set(v[1])) for v in source_groups.values())!=len(lineage):raise ValueError('reused source group/lineage')
    for s in sources:
        rs=sorted((r.step,r.kind) for r in rows if r.source==s)
        if any(kind=='eos' for _,kind in rs[:-1]) or (rs[-1][1]=='eos' and not any(kind=='content' for _,kind in rs[:-1])):raise ValueError('EOS only terminal after a witnessed content row')
    x=np.array([r.values for r in rows],dtype='f8').reshape(len(rows),width)
    return rows,x,(sources,groups,lineage)


def _disjoint(*panels):
    for i,a in enumerate(panels):
        for b in panels[:i]:
            if any(x&y for x,y in zip(a,b)):raise ValueError('source/group/lineage overlap across protected/FIT/CAL cohorts')


def _scores(x,w,chunk=4096):
    # Preserve full ordered vocabulary, avoid copying full FP32 weight matrix
    # to FP64 for actual 50,257-column snapshots.
    out=np.empty((len(x),w.shape[1]),dtype='f8')
    for a in range(0,w.shape[1],chunk):out[:,a:a+chunk]=x@w[:,a:a+chunk].astype('f8')
    return out


def margins(scores,targets):
    s=scores.copy();y=s[np.arange(len(s)),targets].copy();s[np.arange(len(s)),targets]=-np.inf
    return y-s.max(1),s.argmax(1)


@dataclass(frozen=True)
class MarginResult:
    status: str
    reason: str
    old_rank: int
    projected_rank: int
    singular: tuple[float,...]
    target_columns: tuple[int,...]
    base_sha: str
    norm: float | None
    old_drift: float | None
    fit_min_margin: float | None
    cal_min_margin: float | None
    kkt_stationarity: float | None
    kkt_complementarity: float | None
    certificate: tuple | None
    delta_columns: np.ndarray | None
    candidate_columns: np.ndarray | None


def fit_margins(w,token_ids,eos,protected,fit,cal,*,owner,representation,margin=.05,max_norm=1.,rounding_guard=0.,rtol=1.e-12,verify_tol=1.e-8,old_tol=1.e-7):
    """Minimum-norm projector update in target-column-only class, fixed features.

    Exact full-vocab inequalities compress all frozen non-target competitors
    to their actual maximum on each FIT row; all selected target competitors
    retained. Convex QP numerical solution requires feasibility and KKT checks.
    CAL evaluated only after solving, source disjoint; no retry/tuning. Native
    generation and changing encoders/trajectory cannot be inferred.
    """
    w=_mat(w);D,V=w.shape;ids=tuple(token_ids);idmap={v:i for i,v in enumerate(ids)}
    if len(ids)!=V or len(idmap)!=V or eos not in idmap or V<2 or any(isinstance(v,bool) or not isinstance(v,Integral) or v<0 for v in ids):raise ValueError('complete ordered registered vocabulary')
    margin=_real(margin,1.e-12,100.);max_norm=_real(max_norm,0,1.e6);rounding_guard=_real(rounding_guard,0,1.);rtol=_real(rtol,1.e-16,1.e-4);verify_tol=_real(verify_tol,1.e-14,1.e-4);old_tol=_real(old_tol,1.e-14,1.e-2)
    pr,A,pg=_panel(protected,owner,representation,D,idmap,eos);fr,X,fg=_panel(fit,owner,representation,D,idmap,eos);cr,CAL,cg=_panel(cal,owner,representation,D,idmap,eos)
    if not pr or not fr or not cr:raise ValueError('nonempty protected, FIT and independent CAL cohorts')
    _disjoint(pg,fg,cg);before=_sha(w)
    _,q,ra,_=_pinv(A,rtol);Z=X-(X@q.T)@q;_,s,v,r,all_s=_rank(Z,rtol)
    # When all residuals are numerical cancellation noise, relative SVD alone
    # can invent a rank. Bind absolute threshold to original feature scale.
    cutoff=max(float(np.linalg.norm(X,2)),float(np.linalg.norm(A,2)),1.e-100)*rtol
    rr=int(np.sum(s>cutoff));v=v[:rr];r=rr
    fit_target=np.array([idmap[o.target_token] for o in fr]);cal_target=np.array([idmap[o.target_token] for o in cr]);columns=tuple(sorted(set(map(int,fit_target))));K=len(columns);colidx={c:i for i,c in enumerate(columns)}
    if K>64 or r*K>1024 or len(fr)*(K+1)*max(r*K,1)>8_000_000:raise ValueError('bounded detached convex solver')
    def out(status,reason,norm=None,old=None,fm=None,cm=None,stat=None,comp=None,cert=None,delta=None,candidate=None):
        if _sha(w)!=before:raise RuntimeError('projector mutated')
        if delta is not None:delta.setflags(write=False)
        if candidate is not None:candidate.setflags(write=False)
        return MarginResult(status,reason,ra,r,all_s,columns,before,norm,old,fm,cm,stat,comp,cert,delta,candidate)
    protected_target=np.array([idmap[o.target_token] for o in pr]);protected_margin=float(margins(_scores(A,w),protected_target)[0].min())
    if protected_margin<margin-verify_tol or any(not o.eventful for o in pr):return out('refused','protected_baseline_unqualified',cert=(protected_margin,))
    base=_scores(X,w);bm,bj=margins(base,fit_target);req=margin+rounding_guard
    # Global necessary constraints under exact protection and budget, not just
    # target-local solver. No unit-norm assumption on W or X.
    for i,(m,j) in enumerate(zip(bm,bj)):
        if margin-m>math.sqrt(2.)*float(np.linalg.norm(Z[i]))*max_norm+verify_tol:
            return out('global_infeasible_at_budget','one_row_margin_reachability',cert=(i,int(j),float(m),float(np.linalg.norm(Z[i]))))
    for i in range(len(X)):
        for j in range(i):
            a,b=int(fit_target[i]),int(fit_target[j])
            if a==b:continue
            gap=float((base[i,a]-base[i,b])-(base[j,a]-base[j,b]));reach=math.sqrt(2.)*float(np.linalg.norm(Z[i]-Z[j]))*max_norm
            if 2*margin-gap>reach+verify_tol:return out('global_infeasible_at_budget','conflicting_row_pair',cert=(j,i,b,a,gap,reach))
    # Native eventless learning declines a token update; do not convert an
    # absent event into learnable target even if a static feature is nonzero.
    if any(not o.eventful for o in fr):return out('refused','eventless_fit_observation')
    if not r:
        if float(bm.min())<req-verify_tol:return out('refused','no_numerically_resolved_nullspace')
        B=np.zeros((0,K));stat=comp=0.
    else:
        F=X@v.T;aa=[];rhs=[];non=np.ones(V,dtype=bool);non[list(columns)]=False
        for i,y in enumerate(fit_target):
            oy=colidx[int(y)]
            opponents=[int(j) for j in columns if j!=y]
            if non.any():opponents.append(int(np.argmax(np.where(non,base[i],-np.inf))))
            for j in opponents:
                c=np.zeros((K,r));c[oy]=F[i]
                if j in colidx:c[colidx[j]]=-F[i]
                aa.append(c.ravel());rhs.append(req-(base[i,y]-base[i,j]))
        H=np.asarray(aa);h=np.asarray(rhs)
        if np.max(h,initial=0.)<=0.:coef=np.zeros(K*r);stat=comp=0.
        else:
            lp=linprog(np.zeros(K*r),A_ub=-H,b_ub=-h,bounds=[(None,None)]*(K*r),method='highs')
            if not lp.success:
                # Explicit Farkas separation for target-column-only class.
                certlp=linprog(-h,A_eq=np.vstack((H.T,np.ones(len(h)))),b_eq=np.r_[np.zeros(K*r),1.],bounds=(0,None),method='highs')
                if certlp.success and h@certlp.x>verify_tol and np.max(abs(H.T@certlp.x))<=verify_tol:
                    return out('restricted_infeasible','target_column_farkas',cert=(float(h@certlp.x),float(np.max(abs(H.T@certlp.x)))))
                return out('refused','numerical_feasibility_unresolved')
            # Convex dual, lambda >= 0. b = H^T lambda. KKT is sufficient.
            def objective(lam):
                y=H.T@lam;return .5*float(y@y)-float(h@lam),H@y-h
            opt=minimize(objective,np.zeros(len(h)),jac=True,method='L-BFGS-B',bounds=[(0,None)]*len(h),options={'maxiter':5000,'ftol':1.e-15,'gtol':verify_tol*.1})
            lam=np.maximum(opt.x,0.);coef=H.T@lam
            def checks(coef,lam):
                slack=H@coef-h
                return float(np.max(np.maximum(-slack,0.))),float(np.max(abs(coef-H.T@lam),initial=0.)),float(np.max(abs(lam*slack),initial=0.))
            viol,stat,comp=checks(coef,lam)
            if max(viol,stat,comp)>verify_tol:
                # Independent primal solve; active-set NNLS reconstructs KKT.
                p=minimize(lambda b:(.5*float(b@b),b),lp.x,jac=True,method='SLSQP',constraints={'type':'ineq','fun':lambda b:H@b-h,'jac':lambda b:H},options={'maxiter':1000,'ftol':verify_tol*.01})
                coef=p.x;slack=H@coef-h;active=np.flatnonzero(slack<=10*verify_tol);lam=np.zeros(len(h))
                if len(active):
                    try:lam[active]=nnls(H[active].T,coef,maxiter=max(1000,3*len(active)))[0]
                    except RuntimeError:return out('refused','numerical_kkt_unresolved')
                viol,stat,comp=checks(coef,lam)
            if max(viol,stat,comp)>verify_tol:return out('refused','numerical_kkt_unresolved',stat=stat,comp=comp)
        B=coef.reshape(K,r).T
    delta=v.T@B;norm=float(np.linalg.norm(delta))
    if norm>max_norm+verify_tol:return out('restricted_minimum_norm_exceeds_budget','target_column_only_qp',norm=norm,stat=stat,comp=comp)
    oldcol=w[:,list(columns)].astype('f8');candidate=(oldcol+delta).astype(w.dtype);represented=candidate.astype('f8')-oldcol;actualnorm=float(np.linalg.norm(represented));drift=float(np.max(abs(A@represented),initial=0.))
    # All old logits outside selected columns are unchanged bitwise by design.
    fs=base.copy();fs[:,list(columns)]+=X@represented;cm=_scores(CAL,w);cm[:,list(columns)]+=CAL@represented
    fm=float(margins(fs,fit_target)[0].min());cmin=float(margins(cm,cal_target)[0].min())
    if drift>old_tol or actualnorm>max_norm+verify_tol or fm<margin-verify_tol:return out('refused','represented_precision_or_margin',actualnorm,drift,fm,cmin,stat,comp)
    if cmin<margin-verify_tol or any(not o.eventful for o in cr):return out('cal_refused','independent_full_vocab_margin_or_event',actualnorm,drift,fm,cmin,stat,comp)
    return out('qualified_reference','static_rows_only',actualnorm,drift,fm,cmin,stat,comp,delta=represented,candidate=candidate)
