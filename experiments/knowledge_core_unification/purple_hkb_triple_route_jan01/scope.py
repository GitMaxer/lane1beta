"""Finite categorical scope-relative identifiability of a local TT slice.

No target labels are used to construct the allowed scope or its design
row-space. Full allowed design derives from typed categorical coordinates
and pinned source prior. Trusted in-process proof, not a signature.
"""
from hashlib import sha256
import numpy as np
from ..purple_hkb_fast_tape_jan01.tape import leaves
from ..purple_hkb_mixed_transfer_jan01.gate import EPS,errors,operator
from ..purple_hkb_deep_law_jan01.models import CAL_MAE,CAL_MAX
from .routes import ALL,WHOLE,all_cells,full_support,mask_for,side,route_bytes
from ..purple_hkb_packed_domains_jan01.domains import slot
from ..purple_hkb_boolean_route_jan01.lookup import design
ZERO_RATIO=1e-10;MIN_COND=1e-4;SPAN_TOL=1e-10
VERSION=b"purple-triple-scope-v1|structural-upper|fit-cal-guard-span|zero1e-10|cond1e-4|span1e-10"
def rank_info(a):
    s,v=np.linalg.svd(a,full_matrices=False)[1:]
    if not len(s)or not s[0]or not np.isfinite(s).all():return None
    ratio=s/s[0];r=int(np.sum(ratio>ZERO_RATIO))
    if r==0:return None
    return dict(rank=r,condition=float(ratio[r-1]),basis=v[:r],singular=tuple(map(float,ratio)),clear=float(ratio[r-1])>=MIN_COND)

def structural_upper(lib,fam,cells):
    # Exact algebraic rank upper bound from Kronecker factorization:
    # each local design row is l(prefix categories) tensor r(suffix
    # categories); identical categorical tuples imply identical factors.
    # No learned numeric threshold can silently invent an exact nullspace.
    axis=lib.axis(fam);shape=lib.base(fam).arrays()[axis].shape
    left=len({tuple(x[:axis])for x in cells});right=len({tuple(x[axis+1:])for x in cells})
    return min(shape[0],left)*min(shape[2],right)
def certify_rows(D,A,upper=None):
    """Both matrices are designs, not labels. SVD is used only on 4 cols.
    Treat ambiguous tiny-but-nonzero directions as a refusal, not zero.
    Fit must span the entire allowed row-space, including unseen cells.
    """
    s=rank_info(D);f=rank_info(A)
    if s is None or f is None:return None,dict(ok=False,reason="zero/nonfinite design")
    ps=s["basis"];pf=f["basis"]
    # normalized spectral residual, independent of target output labels
    def residual(X,P):
        e=X-(X@P.T)@P
        return float(np.max(np.linalg.norm(e,axis=1)/np.maximum(np.linalg.norm(X,axis=1),np.finfo(float).tiny)))
    ds=residual(D,pf);af=residual(A,ps)
    ok=bool(s["clear"]and f["clear"]and (upper is None or s["rank"]==upper)and s["rank"]==f["rank"]and ds<=SPAN_TOL and af<=SPAN_TOL)
    m=dict(ok=ok,scope_rank=s["rank"],structural_upper=upper,fit_rank=f["rank"],scope_condition=s["condition"],fit_condition=f["condition"],
           scope_singular=s["singular"],fit_singular=f["singular"],scope_uncovered=ds,fit_outside=af,
           reason=None if ok else "insufficient/ambiguous scope row-space")
    return ps if ok else None,m

def fit(lib,fam,i,route,v,x,y,cx,cy,mode="scope",work_cap=30000000,screen=True):
    if not lib.current(fam):return None,dict(ok=False,reason="source stale")
    if len(x)<(8 if route==WHOLE else 6)or len(cx)<12 or not full_support(cx,i,route,v):return None,dict(ok=False,reason="insufficient fit/cal",fit=len(x),cal=len(cx))
    if not np.all(mask_for(x,i,route,v))or not np.all(mask_for(cx,i,route,v)):return None,dict(ok=False,reason="fit/cal outside explicit scope")
    cells=all_cells(i,route,v);A=design(lib,fam,x)
    ls_work=int(len(x)*16)
    if mode=="scope":
        # Necessary observed-error screen first. A tentative LS solution
        # can reject but never becomes a capability without exact allowed
        # rowspace and independent final fit/cal/guard proof.
        C=design(lib,fam,cx);screen_work=0;base_meta=dict(fit=len(x),cal=len(cx),scope_cells=len(cells),work=0,screen_work=0)
        if screen:
            tent=np.linalg.lstsq(A,y-.5,rcond=1e-10)[0]
            fp=A@tent+.5;cp=C@tent+.5;fe=np.abs(fp-y);ce=np.abs(cp-cy)
            screen_work=int(len(x)*16+len(cx)*4)
            base_meta.update(work=screen_work,screen_work=screen_work,
                       screen_fit_max=float(fe.max())if np.isfinite(fe).all()else None,screen_cal_max=float(ce.max())if np.isfinite(ce).all()else None)
            if not (np.isfinite(fe).all()and np.isfinite(ce).all()and fe.max()<=EPS and ce.max()<=EPS):
                return None,{**base_meta,"ok":False,"reason":"observed tentative mismatch; no scope proof attempted"}
        proof_work=int(48*(2*len(cells)+len(x)+len(cx)))
        if screen_work+ls_work+proof_work>work_cap:return None,{**base_meta,"ok":False,"reason":"scope proof work cap"}
        D=design(lib,fam,cells);upper=structural_upper(lib,fam,cells);basis,m=certify_rows(D,A,upper)
        cb,cm=certify_rows(D,C,upper);m["cal_span"]=cm
        m.update(fit=len(x),cal=len(cx),scope_cells=len(cells),work=screen_work+ls_work+proof_work,fit_ls_work=ls_work,span_work=proof_work,screen_work=screen_work)
        if basis is None or cb is None:return None,{**m,"ok":False,"reason":"insufficient fit or selection-cal scope span"}
        B=A@basis.T;coef=basis.T@np.linalg.lstsq(B,y-.5,rcond=None)[0]
    elif mode in ("strict","naive"):
        f=rank_info(A)
        if f is None:return None,dict(ok=False,reason="zero/nonfinite fit design",work=ls_work)
        m=dict(ok=mode=="naive"or f["rank"]==4 and f["clear"],fit_rank=f["rank"],fit_condition=f["condition"],fit_singular=f["singular"],
               fit=len(x),cal=len(cx),scope_cells=len(cells),work=ls_work,fit_ls_work=ls_work,span_work=0)
        if mode=="strict":
            if not m["ok"]:return None,{**m,"reason":"strict ambient rank4"}
            coef=np.linalg.lstsq(A,y-.5,rcond=None)[0]
        else:
            coef=np.linalg.pinv(A,rcond=1e-7)@(y-.5)
    else:raise ValueError("unknown observability mode")
    blob=np.asarray(coef,dtype="<f8").tobytes();model=operator(lib,fam,i,blob)
    f=errors(model,x,y);c=errors(model,cx,cy);ok=bool(np.all(np.isfinite(f))and f.max()<=EPS and np.all(np.isfinite(c))and c.max()<=EPS)
    m.update(ok=ok,mode=mode,fit_max=float(f.max())if np.isfinite(f).all()else None,cal_max=float(c.max())if np.isfinite(c).all()else None,
             coefficient_norm=float(np.linalg.norm(coef)),reason=None if ok else "observed fit/cal mismatch")
    return blob if ok else None,m

def fit_cells(tape,i,route,v,part="fit"):
    # No numeric alpha labels read. Source-complete current chain metadata
    # already contains coordinates/partition, not target response truth.
    x=sorted(c.cell for c in leaves(tape.roots[0])if c.part==part and slot(c.cell)==i and side(c.cell,route)==v)
    return np.asarray(x,dtype=int).reshape(-1,6)

def certificate(lib,fam,i,route,v,blob,tape,guard_tape,mode):
    """Combined exact input and output digest. No extra retained matrices.
    Trusted admission already verified scope-rank proof for these exact
    design bytes. Current source/target authority + immutable State identity
    + certificate binds the same evidence on every read. No SVD rerun needed
    if exact bytes have not changed; never infer on a different scope.
    """
    cells=all_cells(i,route,v)
    if mode!="scope":
        return sha256(operator(lib,fam,i,blob).predict(cells).astype("<f8").tobytes()).digest()
    x=fit_cells(tape,i,route,v);c=fit_cells(tape,i,route,v,"validate");g=fit_cells(guard_tape,i,route,v,"validate")
    D=design(lib,fam,cells).astype("<f8");A=design(lib,fam,x).astype("<f8");C=design(lib,fam,c).astype("<f8");G=design(lib,fam,g).astype("<f8")
    outputs=operator(lib,fam,i,blob).predict(cells).astype("<f8")
    h=sha256();h.update(VERSION);h.update(mode.encode());h.update(lib.prior_digest(fam));h.update(bytes((i,v)));rb=route_bytes(route);h.update(bytes((len(rb),)));h.update(rb);h.update(bytes((structural_upper(lib,fam,cells),)))
    for data in (cells.astype("<u1").tobytes(),D.tobytes(),x.astype("<u1").tobytes(),A.tobytes(),c.astype("<u1").tobytes(),C.tobytes(),g.astype("<u1").tobytes(),G.tobytes(),blob,outputs.tobytes()):
        h.update(len(data).to_bytes(8,"little"));h.update(data)
    return h.digest()

def select_support(lib,fam,tape,i,route,v,part,candidates,budget=4):
    """Metadata-only active acquisition: prioritize missing robust design
    directions then improve conditioning. No values/held answers supplied.
    Candidate coordinates must be disjoint independent source addresses.
    """
    from time import perf_counter
    t=perf_counter();cand=sorted(set(tuple(map(int,z))for z in candidates))
    if len(cand)<budget:raise ValueError("insufficient independent source address pool")
    x=fit_cells(tape,i,route,v,part);D=design(lib,fam,all_cells(i,route,v));A=design(lib,fam,x)
    if not all(mask_for(np.asarray(cand),i,route,v)):raise ValueError("candidate lies outside scope")
    existing={tuple(z)for z in x}
    if existing&set(cand):raise ValueError("candidate already observed in partition")
    work=0;picked=[];steps=[]
    def robust(M):
        s,V=np.linalg.svd(M,full_matrices=False)[1:]
        if not len(s)or not s[0]:return 0,0.,np.empty((0,M.shape[1]))
        r=int(np.sum(s/s[0]>=MIN_COND));return r,float(s[r-1]/s[0])if r else 0.,V[:r]
    initial=robust(A);rows=design(lib,fam,np.asarray(cand,dtype=int));lookup={c:row for c,row in zip(cand,rows)}
    # Passive metadata-only support diagnostic at identical address budget;
    # neither active nor passive planner receives any target outcomes.
    seed=int.from_bytes(sha256(np.asarray(cand,dtype="<u1").tobytes()+part.encode()).digest()[:8],"little")
    passive=tuple(cand[int(j)]for j in np.random.default_rng(seed).choice(len(cand),budget,replace=False))
    passive_design=np.vstack((A,np.asarray([lookup[c]for c in passive])))
    _,passive_proof=certify_rows(D,passive_design,structural_upper(lib,fam,all_cells(i,route,v)))
    for _ in range(budget):
        before,_,P=robust(A);best=None
        for c in cand:
            row=lookup[c];aa=np.vstack((A,row));r,cond,_=robust(aa);work+=int(len(aa)*16)
            residual=float(np.linalg.norm(row-(row@P.T)@P)/max(np.linalg.norm(row),np.finfo(float).tiny))
            score=(r,cond,residual)
            if best is None or score>best[0]:best=(score,c,row)
        _,c,row=best;cand.remove(c);picked.append(c);A=np.vstack((A,row));r,cond,_=robust(A);steps.append(dict(cell=c,rank_before=before,rank_after=r,condition=cond))
    basis,proof=certify_rows(D,A,structural_upper(lib,fam,all_cells(i,route,v)))
    return tuple(picked),dict(initial_robust_rank=initial[0],initial_condition=initial[1],steps=steps,proof=proof,passive=dict(cells=passive,proof=passive_proof),work=work,wall_ms=(perf_counter()-t)*1000)
