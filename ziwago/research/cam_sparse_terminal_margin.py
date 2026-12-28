"""Experimental detached active-set solver for full-vocabulary terminal margin.

No native owner, tick, decoder or W installation. Only caller-observed frozen
fit/terminal rows. Full-vocabulary block primal scans (including native-style
FP32 row products) and a sparse feasible simplex dual extended with zeros.
The active-set subproblem is a heuristic; failure returns no candidate.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch

from .cam_certified_maxmin_credit import _dual_search

_MAX_BYTES=128<<20
_MAX_VOCAB=50257
_PAD=1e-8
_TOL=1e-6

@dataclass(frozen=True)
class SparseTerminalPolicy:
    radius:float=2.
    margin:float=.15
    terminal_fraction:float=.5
    terminal_drift_cap:float=1.5
    active_cap:int=256
    outer_rounds:int=8
    inner_iterations:int=1024
    block_size:int=256
    fit_cap:int=32
    polish_rounds:int=0
    polish_gap:float=1e-4
    terminal_cap:int=8

    def __post_init__(self):
        if (any(type(x) not in (int,float) or not math.isfinite(x) for x in (self.radius,self.margin,self.terminal_fraction,self.terminal_drift_cap))
                or not 0<self.radius<=2 or not .15<=self.margin<=1 or not .5<=self.terminal_fraction<=1
                or not 0<self.terminal_drift_cap<=1.5 or type(self.active_cap) is not int or not 8<=self.active_cap<=512
                or type(self.outer_rounds) is not int or not 1<=self.outer_rounds<=16
                or type(self.inner_iterations) is not int or not 1<=self.inner_iterations<=8192
                or type(self.block_size) is not int or not 1<=self.block_size<=512
                or type(self.fit_cap) is not int or self.fit_cap not in (32,48,96)
                or type(self.terminal_cap) is not int or self.terminal_cap not in (8,24)
                or (self.terminal_cap==24 and self.fit_cap!=96)
                or type(self.polish_rounds) is not int or not 0<=self.polish_rounds<=8
                or self.polish_rounds>=self.outer_rounds
                or type(self.polish_gap) not in (int,float) or not math.isfinite(self.polish_gap) or not 1e-7<=self.polish_gap<=.01):
            raise ValueError("Bounded sparse terminal-margin policy required")

def _validate(W,X,Y,T,eos,p):
    if (type(p) is not SparseTerminalPolicy or any(type(q) is not torch.Tensor for q in (W,X,Y,T))
            or W.ndim!=2 or X.ndim!=2 or T.ndim!=2 or Y.ndim!=1 or W.shape[0]!=X.shape[1] or T.shape[1]!=W.shape[0]
            or not 1<=W.shape[0]<=1024 or not 3<=W.shape[1]<=_MAX_VOCAB or W.numel()*W.element_size()>_MAX_BYTES
            or not 2<=len(X)<=p.fit_cap or not 1<=len(T)<=p.terminal_cap or len(Y)!=len(X)
            or any(q.device.type!="cpu" for q in (W,X,Y,T)) or any(q.dtype!=torch.float32 for q in (W,X,T)) or Y.dtype!=torch.long
            or any(q.requires_grad for q in (W,X,T)) or any(not bool(torch.isfinite(q).all()) for q in (W,X,T))
            or not 0<=int(Y.min())<=int(Y.max())<W.shape[1] or type(eos) is not int or not 0<=eos<W.shape[1]
            or bool((X.norm(dim=1)<=1e-8).any() or (T.norm(dim=1)<=1e-8).any())):
        raise ValueError("Exact bounded frozen CPU terminal-margin bank required")
    if p.active_cap<len(X)+3*len(T):
        raise ValueError("Active cap cannot cover one constraint per family and row")

def _native_logits(X,W):
    return torch.stack([x@W for x in X])

def _margin(z,targets):
    vals=z.gather(1,targets[:,None]).squeeze(1)
    copy=z.clone();copy.scatter_(1,targets[:,None],-torch.inf)
    return vals-copy.max(1).values

def _padding(u):
    return _PAD*torch.maximum(torch.ones_like(u),u)

# Constraints are (kind, global row, rival/column, sign).
# kind=0 fit margin, kind=1 EOS margin, kind=2 +/- absolute drift.
def _scan(W,C,X,Y,T,eos,floors,p,nt0):
    """Independently scan all rivals and signed terminal drift, no active filter.

    Native-style complete vocabulary row products are separate from block
    FP64 lower bounds; numerical outward padding is not interval arithmetic.
    Stable lowest token index breaks exact ties.
    """
    x=X.double();t=T.double();allx=torch.cat((x,t));n=len(X);k=len(T);v=W.shape[1]
    m=float(p.margin);cap=float(p.terminal_drift_cap)
    targets=torch.cat((Y,torch.full((k,),eos,dtype=torch.long)))
    threshold=torch.cat((torch.full((n,),m,dtype=torch.float64),floors))
    target_cols=C[:,targets].T.double()
    target_scores=(allx*target_cols).sum(1)
    target_scale=(allx.abs()*target_cols.abs()).sum(1)
    # per-row best full-vocab affine slack, no eager O(vocab^2) constraints
    best=torch.full((n+k,),torch.inf,dtype=torch.float64)
    best_ix=torch.full((n+k,),-1,dtype=torch.long)
    drift_best=torch.full((2,k),torch.inf,dtype=torch.float64)
    drift_ix=torch.full((2,k),-1,dtype=torch.long)
    padded=torch.inf;norm_parts=[];true_drift=0.
    for lo in range(0,v,p.block_size):
        hi=min(v,lo+p.block_size);c=C[:,lo:hi].double();base=W[:,lo:hi].double()
        delta=c-base
        z=allx@c
        slack=target_scores[:,None]-z-threshold[:,None]
        scale=target_scale[:,None]+allx.abs()@c.abs()+threshold[:,None].abs()
        inside=torch.where((targets>=lo)&(targets<hi))[0]
        slack[inside,targets[inside]-lo]=torch.inf
        vals,ix=slack.min(1);changed=vals<best
        best[changed]=vals[changed];best_ix[changed]=lo+ix[changed]
        padded=min(padded,float((slack-_padding(scale)).min()))
        td=t@delta;drift_scale=t.abs()@delta.abs()+cap
        true_drift=max(true_drift,float(td.abs().max()))
        for sidx,sign in enumerate((-1,1)):
            ds=cap+sign*td
            vals,ix=ds.min(1);changed=vals<drift_best[sidx]
            drift_best[sidx,changed]=vals[changed];drift_ix[sidx,changed]=lo+ix[changed]
            padded=min(padded,float((ds-_padding(drift_scale)).min()))
        norm_parts.append(float(delta.square().sum()))
    norm=math.sqrt(math.fsum(norm_parts))
    nx=_native_logits(X,C);nt=_native_logits(T,C)
    if not bool(torch.isfinite(nx).all() and torch.isfinite(nt).all()):raise RuntimeError("Nonfinite native FP32 witness")
    nm=_margin(nx,Y).double();tm=_margin(nt,torch.full((k,),eos,dtype=torch.long)).double()
    nd=float((nt-nt0).abs().max())
    native_lower=min(float(nm.min())-m,float((tm-floors).min()),cap-nd)
    raw_lower=min(float(best.min()),float(drift_best.min()))
    choices=[(float(best[i]),(0 if i<n else 1,i,int(best_ix[i]),0)) for i in range(n+k)]
    choices += [(float(drift_best[s,i]),(2,n+i,int(drift_ix[s,i]),sign)) for s,sign in enumerate((-1,1)) for i in range(k)]
    choices.sort(key=lambda q:(q[0],q[1]))
    return dict(raw_lower=raw_lower,rounded_primal_lower=float(padded),native_fp32_primal_lower=native_lower,
                native_fp32_fit_margin=float(nm.min()),native_fp32_terminal_margins=tm.tolist(),
                native_fp32_terminal_max_logit_drift=nd,protected_terminal_max_logit_drift=true_drift,
                rounded_candidate_norm=norm,rounded_candidate_norm_upper=norm+_PAD*max(1.,norm),
                checked_fit_rivals=n*(v-1),checked_terminal_rivals=k*(v-1),checked_signed_terminal_drift=2*k*v,
                worst_by_family=choices)

def _literal(c,targets):
    kind,row,col,sign=c
    if kind==2:return ((col,sign),)
    return ((int(targets[row]),1),(col,-1))

def _workset(W,allx,targets,active,floors,p,initial=None):
    # Rank-one Gram over active constraints only. No vocabulary-width U.
    n=len(targets)-len(floors);q=len(active)
    rows=torch.tensor([c[1] for c in active],dtype=torch.long)
    lits=[_literal(c,targets) for c in active]
    a=torch.tensor([l[0][0] for l in lits],dtype=torch.long)
    sa=torch.tensor([l[0][1] for l in lits],dtype=torch.float64)
    b=torch.tensor([l[1][0] if len(l)==2 else -1 for l in lits],dtype=torch.long)
    sb=torch.tensor([l[1][1] if len(l)==2 else 0 for l in lits],dtype=torch.float64)
    signs=(a[:,None]==a[None,:]).double()*sa[:,None]*sa[None,:]
    signs+=(a[:,None]==b[None,:]).double()*sa[:,None]*sb[None,:]
    signs+=(b[:,None]==a[None,:]).double()*sb[:,None]*sa[None,:]
    signs+=(b[:,None]==b[None,:]).double()*sb[:,None]*sb[None,:]
    xx=allx@allx.T;gram=xx[rows[:,None],rows[None,:]]*signs
    gram=(gram+gram.T)*.5
    vals=[];scales=[]
    for c,l in zip(active,lits,strict=True):
        kind,row,_,_=c
        if kind==2:val=float(p.terminal_drift_cap);scale=val
        else:
            floor=float(p.margin if kind==0 else floors[row-n])
            val=sum(sign*float(allx[row]@W[:,col].double()) for col,sign in l)-floor
            scale=sum(float(allx[row].abs()@W[:,col].double().abs()) for col,_ in l)+abs(floor)
        vals.append(val);scales.append(scale)
    g=torch.tensor(vals,dtype=torch.float64)
    if not bool(torch.isfinite(gram).all() and torch.isfinite(g).all()):raise RuntimeError("Nonfinite sparse dual")
    lam,it,reason=_dual_search(gram,g,float(p.radius),p.inner_iterations,initial=initial)
    # Only unique dual columns are materialized. Sparse extension to the full
    # constraint simplex gives a legitimate mathematical upper bound.
    cols=sorted(set(col for l in lits for col,_ in l));ind={col:i for i,col in enumerate(cols)}
    dual=torch.zeros((W.shape[0],len(cols)),dtype=torch.float64);abs_dual=torch.zeros_like(dual)
    for c,l,wi in zip(active,lits,lam,strict=True):
        for col,sign in l:
            dual[:,ind[col]]+=allx[c[1]]*(wi*sign)
            abs_dual[:,ind[col]]+=allx[c[1]].abs()*wi
    norm=float(dual.norm());a0=float(lam@g);upper=a0+float(p.radius)*norm
    pad=_PAD*max(1.,float(lam@torch.tensor(scales,dtype=torch.float64))+float(p.radius)*float(abs_dual.norm()))
    upper+=pad
    C=W.clone()
    if norm>1e-14:
        idx=torch.tensor(cols,dtype=torch.long)
        C[:,idx]=(W[:,idx].double()+dual*(float(p.radius)*(1.-1e-6)/norm)).float()
    if not bool(torch.isfinite(C).all()) or not math.isfinite(upper):raise RuntimeError("Nonfinite sparse witness")
    witness=[dict(kind=c[0],row=c[1],column=c[2],sign=c[3],weight=float(wi)) for c,wi in zip(active,lam,strict=True) if wi>0]
    initial_witness=[] if initial is None else [dict(kind=c[0],row=c[1],column=c[2],sign=c[3],weight=float(wi)) for c,wi in zip(active,initial,strict=True) if wi>0]
    return C,dict(dual_upper=upper,dual_a=a0,dual_b=norm,dual_numeric_pad=pad,iterations=it,search_reason=reason,
                  active_constraints=q,active_gram_entries=q*q,dual_columns=len(cols),simplex_weights=witness,
                  warm_started=initial is not None,initial_simplex_weights=initial_witness),lam

def solve_sparse_terminal_margin(W,X,Y,T,eos,policy=SparseTerminalPolicy()):
    """Bounded monotonic constraint generation plus full primal verification.

    Returns candidate ONLY on a positive full FP64 and native-style FP32
    witness; detached, no write. A negative sparse dual upper can disprove
    feasibility. Unknown/budget/no improvement remain no-candidate.
    """
    _validate(W,X,Y,T,eos,policy);p=policy
    n=len(X);k=len(T);allx=torch.cat((X.double(),T.double()))
    targets=torch.cat((Y,torch.full((k,),eos,dtype=torch.long)))
    nx0=_native_logits(X,W);nt0=_native_logits(T,W)
    # Both original arithmetic domains independently prefer EOS.
    t=T.double();base_eos=t@W[:,eos].double()
    max_rival=torch.full((k,),-torch.inf,dtype=torch.float64)
    for lo in range(0,W.shape[1],p.block_size):
        hi=min(W.shape[1],lo+p.block_size);z=t@W[:,lo:hi].double()
        if lo<=eos<hi:z[:,eos-lo]=-torch.inf
        max_rival=torch.maximum(max_rival,z.max(1).values)
    terminal64=base_eos-max_rival
    terminal32=_margin(nt0,targets[n:]).double()
    if not bool(torch.isfinite(nx0).all() and torch.isfinite(nt0).all()) or min(float(terminal64.min()),float(terminal32.min()))<=_TOL:
        raise ValueError("Only naturally EOS-winning terminal rows may be guarded")
    floors=(float(p.terminal_fraction)*torch.maximum(terminal64,terminal32)).clamp_min(float(p.margin))
    before=_scan(W,W,X,Y,T,eos,floors,p,nt0)
    common=dict(certificate_kind="active_set_full_rival_terminal_margin_v1",radius=float(p.radius),margin=float(p.margin),
                terminal_fraction=float(p.terminal_fraction),terminal_drift_cap=float(p.terminal_drift_cap),vocab_size=W.shape[1],
                fit_rows=n,fit_cap=p.fit_cap,terminal_rows=k,total_constraints=(n+k)*(W.shape[1]-1)+2*k*W.shape[1],
                configured_active_cap=p.active_cap,outer_budget=p.outer_rounds,inner_budget=p.inner_iterations,block_size=p.block_size,
                polish_rounds=p.polish_rounds,polish_gap=p.polish_gap,
                original_min_slack=before["raw_lower"],original_native_fp32_min_slack=before["native_fp32_primal_lower"],
                terminal_original_margins=terminal64.tolist(),native_original_terminal_margins=terminal32.tolist(),
                terminal_required_margins=floors.tolist(),certificate_conditional_on_frozen_features=True,
                actual_projector_writes=0,physical_ticks=0,native_owner_installed=False,release_permitted=False)
    if p.terminal_cap!=8:common["terminal_cap"]=p.terminal_cap
    if min(before["rounded_primal_lower"],before["native_fp32_primal_lower"])>=0:
        return None,dict(**common,status="already_satisfied",stop_reason="original_full_witness",rounds=[],scan=before)
    active=[c for _,c in before["worst_by_family"]];seen=set(active);rounds=[]
    best_upper=math.inf;best_dual=None;last=None
    best=None;best_slack=-math.inf;first_admitted=None;initial=None
    stop="round_budget"
    for outer in range(p.outer_rounds):
        C,dual,lam=_workset(W,allx,targets,active,floors,p,initial)
        scan=_scan(W,C,X,Y,T,eos,floors,p,nt0)
        if scan["rounded_primal_lower"]>dual["dual_upper"]+1e-5 and dual["dual_b"]>1e-14:
            raise RuntimeError("Numerical sparse primal-dual inconsistency")
        slack=min(scan["rounded_primal_lower"],scan["native_fp32_primal_lower"])
        admitted=(slack>=_TOL and scan["rounded_candidate_norm_upper"]<=p.radius
                  and scan["protected_terminal_max_logit_drift"]<=p.terminal_drift_cap
                  and scan["native_fp32_terminal_max_logit_drift"]<=p.terminal_drift_cap)
        if dual["dual_upper"]<best_upper:best_upper=dual["dual_upper"];best_dual=dual
        roundrow=dict(**dual,scan=scan,admitted=bool(admitted))
        rounds.append(roundrow);last=scan
        if admitted:
            if first_admitted is None:first_admitted=outer
            if slack>best_slack:
                best=(C,scan,dual,outer);best_slack=slack
            if not p.polish_rounds:
                return C,dict(**common,status="certified_feasible",stop_reason="full_primal_witness",rounds=rounds,scan=scan,dual=dual,
                              selected_round=outer,first_admitted_round=outer,best_dual_upper=best_upper,certified_gap_upper=max(0.,best_upper-best_slack))
        if best is not None:
            if best_slack>best_upper+1e-5:raise RuntimeError("Polished sparse bound contradicts feasible witness")
            if best_upper-best_slack<=p.polish_gap:stop="polish_gap";break
            if outer-first_admitted>=p.polish_rounds:stop="polish_budget";break
        elif best_upper<-1e-5:
            return None,dict(**common,status="certified_infeasible",stop_reason="sparse_dual_bound",rounds=rounds,scan=scan,dual=best_dual)
        fresh=[c for _,c in scan["worst_by_family"] if c not in seen]
        spare=p.active_cap-len(active)
        added=fresh[:spare]
        # Prior to first feasible witness retain the exact default search.
        # Only polishing continues a feasible simplex by zero-extension.
        if not added:
            if best is None or not p.polish_rounds or dual["search_reason"]!="budget":
                stop="active_stationary" if not fresh else "active_cap";break
        active.extend(added);seen.update(added)
        initial=(torch.cat((lam,torch.zeros(len(added),dtype=lam.dtype))) if best is not None and p.polish_rounds else None)
    if best is not None:
        C,scan,dual,chosen=best
        return C,dict(**common,status="certified_feasible",stop_reason=stop,rounds=rounds,scan=scan,dual=dual,
                      selected_round=chosen,first_admitted_round=first_admitted,best_dual_upper=best_upper,
                      certified_gap_upper=max(0.,best_upper-best_slack))
    return None,dict(**common,status="unresolved_no_candidate",stop_reason=stop,rounds=rounds,scan=last,dual=best_dual)


def apply_sparse_terminal_margin(core,*,policy,X,Y,T,bank_sha256,anchor_sha256,source_sha256,disposable=False):
    """Explicit experimental W-only application after full-rival verification.

    Exact idle disposable native owner, actual caller-bound feature bank;
    no default runtime hook, native training update, or physical tick. Large
    synthetic numerical stress is not permission to install on a large owner.
    """
    from ziwago.organism.evaluation_ownership import require_evaluation_access
    require_evaluation_access(core)
    from .cam_scope_lease import require_retrieval_scope_access
    require_retrieval_scope_access()
    from .cam_stepwise import _identity
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    loop=core.spiking_language_loop
    if (disposable is not True or _identity(core)!=anchor_sha256 or source_sha256!=runtime_source_sha256()
            or core._evaluation_depth or core.life.training_active or not loop.learning_enabled or getattr(loop,"mode",None)!="normal"
            or getattr(loop,"decoder_axis",None) is not None or not getattr(loop,"projector_updates_enabled",True)
            or getattr(loop,"projector_optimizer","sgd")!="sgd" or getattr(loop,"projector_weight_decay",0.)!=0.
            or data_sha256([X,Y,T])!=bank_sha256):
        raise ValueError("Exact idle disposable sparse terminal-margin owner required")
    require_quiescent_prediction_credit(loop,"sparse terminal-margin source credit")
    eos=loop.token_to_col.get(core.eos_token_id)
    def protected():
        state=core.export_runtime_state()
        state["spiking_language_loop"].pop("w_projector")
        return data_sha256(state)
    witness=protected();clock=int(core.chemistry.tick);updates=loop.total_updates
    before=loop.w_projector.detach().clone()
    candidate,receipt=solve_sparse_terminal_margin(before,X,Y,T,eos,policy)
    writes=int(candidate is not None)
    if bool(writes)!=(receipt["status"]=="certified_feasible") or receipt["actual_projector_writes"]!=0 or receipt["native_owner_installed"]:
        raise RuntimeError("Sparse detached solver returned inconsistent admission")
    try:
        if candidate is not None:
            with torch.no_grad():loop.w_projector.copy_(candidate)
            if not torch.equal(loop.w_projector,candidate):raise RuntimeError("Rounded sparse witness installation mismatch")
        if protected()!=witness or int(core.chemistry.tick)!=clock or loop.total_updates!=updates or data_sha256([X,Y,T])!=bank_sha256:
            raise RuntimeError("Sparse terminal-margin credit changed nonprojector state")
    except BaseException:
        with torch.no_grad():loop.w_projector.copy_(before)
        raise
    before_sha=data_sha256(before);after_sha=data_sha256(loop.w_projector)
    if not writes and before_sha!=after_sha:raise RuntimeError("Nonadmitted sparse write changed W")
    # Keep detached solver receipt and actual owner write count distinct.
    return dict(detached_solver=receipt,status=receipt["status"],bank_sha256=bank_sha256,projector_before_sha256=before_sha,
                projector_after_sha256=after_sha,actual_projector_atomic_writes=writes,
                native_learn_batch_updates=0,physical_ticks=0,protected_exact=True,
                native_owner_installed=bool(writes),release_permitted=False)
