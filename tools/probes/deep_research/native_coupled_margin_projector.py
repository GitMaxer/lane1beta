"""V630 native local margin-feasible replay, same directional displacement budget.

Reference direction is the exact old-score nullspace. Alternative raw direction
is rescaled to its norm, not amplified, preserving the per-credit gain budget.
All target/rival/EOS writes share one feasible scale over full-vocab old margins.
This is a research-only alternative; no generative hook or default activation.
"""
from __future__ import annotations
from contextlib import contextmanager
import math
import torch
from ziwago.cortex import spiking_language as sl
from .native_coupled_margin_guard import CoupledMarginGuard
from .native_waterfill_local_projector import multi_plan, directional_limit

def reference_basis(features):
    x=features.double()
    _,s,vh=torch.linalg.svd(x,full_matrices=False)
    if float(s[0])<=0:raise ValueError("zero physical trace inventory")
    rank=int((s>max(x.shape)*torch.finfo(x.dtype).eps*float(s[0])).sum())
    return vh[:rank].T.contiguous()

@torch.no_grad()
def matched_direction(read,q,blend=1.):
    """Fixed blend of physical read and exact-null direction, matched norm."""
    if type(blend) not in (int,float) or not 0<=blend<=1:
        raise ValueError("invalid preregistered direction blend")
    x=read.double()
    residual=x-q@(q.T@x)
    r2=float(residual.square().sum());x2=float(x.square().sum())
    if not math.isfinite(x2+r2) or x2<=1e-12:
        raise ValueError("invalid actual read")
    raw=residual+float(blend)*(x-residual)
    d2=float(raw.square().sum())
    d=raw*math.sqrt(r2/d2) if d2>1e-12 and r2>1e-10*x2 else torch.zeros_like(raw)
    actual=float(d.square().sum());slope=float(x@d)
    if abs(actual-r2)>1e-8*max(1.,x2) and actual>0.:
        raise RuntimeError("matched directional norm mismatch")
    degenerate=actual<=1e-10*x2 or slope<=1e-12
    return d,dict(rank=q.shape[1],feature_norm_sq=x2,residual_norm_sq=actual,
                   reference_residual_norm_sq=r2,residual_fraction=r2/x2,
                   score_slope=slope,degenerate=degenerate,blend=float(blend))

@torch.no_grad()
def coupled_local_delta(weights,read,scores,target,eos,*,gain,anchor_norms,guard,q,
                        cap=1.25,content_margin=.1,stop_margin=.1,blend=1.,direction_policy="raw",guard_q=None,preview_mode="full"):
    if (weights.ndim!=2 or tuple(weights.shape)!=(len(read),len(scores))
            or type(target) is not int or type(eos) is not int or not 0<=target<len(scores)
            or not 0<=eos<len(scores) or not 0<gain<=2.5 or not 1<=cap<=2
            or not 0<=content_margin<=1 or not 0<=stop_margin<=1
            or anchor_norms.shape!=(len(scores),) or not bool(torch.isfinite(scores).all())):
        raise ValueError("invalid bounded coupled native credit")
    if direction_policy not in ("raw","slab"):
        raise ValueError("unapproved direction policy")
    x=read.to(weights)
    d,geometry=matched_direction(x,q,blend)
    slope=geometry["score_slope"];s=scores.detach().double()
    a=b=0.;plan=None;rivals={};coefs={}
    if target==eos:
        other=s.clone();other[eos]=-torch.inf
        gap=float(s[eos]-other.max())
        role_before=gap
        content_before=None
        if not geometry["degenerate"]:
            b=min(max(0.,stop_margin-gap)/slope,directional_limit(weights[:,eos],d,float(anchor_norms[eos])*cap,gain))
            if b:coefs[eos]=b
    else:
        other=s.clone();other[eos]=-torch.inf;other[target]=-torch.inf
        content_before=float(s[target]-other.max())
        role_before=float(s[target]-s[eos])
        if not geometry["degenerate"]:
            plan=multi_plan(weights,s,target,eos,d,geometry,anchor_norms,cap,gain,content_margin,"waterfill")
            a=float(plan["target_step"]);rivals={int(c):float(v) for c,v in plan["rival_steps"].items()}
            if a:coefs[target]=a
            coefs.update(rivals)
            # Original baseline computes EOS after proposed target gain.
            b=-min(max(0.,stop_margin-(role_before+a*slope))/slope,
                   directional_limit(weights[:,eos],-d,float(anchor_norms[eos])*cap,gain))
            if b:coefs[eos]=b
    if math.hypot(a,*rivals.values())>gain+1e-9 or abs(b)>gain+1e-9:
        raise RuntimeError("matched coefficient budget exceeded")
    selection=None
    if coefs:
        radii={c:float(anchor_norms[c])*cap for c in coefs}
        if direction_policy=="slab":
            from .native_margin_slab_candidate import select_slab_candidate
            base_q=reference_basis(guard.x) if guard_q is None else guard_q
            budget=float(d.square().sum())
            # The full protected inventory includes dynamic rows at mixed.
            # A wide-only nullspace direction is not necessarily feasible there.
            xd=x.double()
            ref=xd-base_q@(base_q.T@xd)
            ref_norm=float(ref.norm())
            ref=ref*(math.sqrt(budget)/ref_norm) if ref_norm>1e-12 else torch.zeros_like(ref)
            d,selection=select_slab_candidate(guard,weights,x,s,target,eos,coefs,d,ref,radii,
                        content_margin=content_margin,stop_margin=stop_margin,budget_sq=budget,preview_mode=preview_mode)
            actual=float(d.square().sum())
            if actual>budget+1e-8*max(1.,budget):
                raise RuntimeError("slab selected outside reference displacement budget")
            geometry=dict(geometry,proposed_ray_norm_sq=geometry["residual_norm_sq"],residual_norm_sq=actual,
                          score_slope=float(xd@d),direction_policy=direction_policy)
        if selection is not None:
            rollback_cols={c:weights[:,c].clone() for c in coefs}
            rollback_checkpoint=guard.score_checkpoint(coefs) if hasattr(guard,"score_checkpoint") else None
            rollback_scores=guard.scores if rollback_checkpoint is None else None
            rollback_counts=(guard.writes,guard.transactions)
        receipt=guard.apply(weights,{c:v*d for c,v in coefs.items()},radii)
        if selection is not None:
            expected=selection["preview"][selection["chosen"]]
            if abs(expected["scale"]-receipt["scale"])>1e-10 or abs(expected["rounded_delta_norm"]-receipt["actual_delta_norm"])>1e-6:
                for c,old in rollback_cols.items():weights[:,c].copy_(old)
                if rollback_checkpoint is not None:guard.restore_score_checkpoint(weights,rollback_checkpoint)
                else:
                    guard.scores=rollback_scores
                    guard.writes,guard.transactions=rollback_counts
                raise RuntimeError("slab preview/rounded write divergence")
    else:
        receipt=dict(columns=[],requested_columns=[],scale=0.,margin_scale=1.,norm_scale=1.,
                     content_shortfall=0.,role_shortfall=0.,actual_delta_norm=0.,requested_delta_norm=0.)
    # Retain exact declared column inventory and full current-row margin.
    after=s.clone()
    for c in receipt["columns"]:
        after[c]=x.double()@weights[:,c].double()
    if target==eos:
        others=after.clone();others[eos]=-torch.inf
        role_after=float(after[eos]-others.max());content_after=None
    else:
        others=after.clone();others[eos]=-torch.inf;others[target]=-torch.inf
        content_after=float(after[target]-others.max())
        role_after=float(after[target]-after[eos])
    row=dict(role="STOP" if target==eos else "CONTINUE",target=target,eos=eos,
                role_margin_before=role_before,content_margin_before=content_before,
                role_margin_after=role_after,content_margin_after=content_after,
                content_step=a,eos_step=b,all_rival_steps={str(c):v for c,v in rivals.items()},
                multi_plan=plan,orthogonal_geometry=geometry,actual_columns=receipt["columns"],
                actual_delta_norm=receipt["actual_delta_norm"],requested_delta_norm=receipt["requested_delta_norm"],
                coupled=receipt,competition="coupled_waterfill")
    if direction_policy=="slab":row["direction_selection"]=selection
    return row


@contextmanager
def scoped_coupled_projector(loop,eos_token_id,*,features,targets,reference_features=None,
                             source_norms,summary,cap=1.25,blend=1.,content_margin=.1,stop_margin=.1,direction_policy="raw",preview_mode="full",transaction_mode="full"):
    """Own only the native _update_projector call for actual/latest predictions."""
    if eos_token_id not in loop.token_to_col or len(loop.token_ids)!=len(loop.token_to_col):
        raise ValueError("registered full vocabulary required")
    if loop.projector_optimizer!="sgd" or loop.projector_weight_decay!=0.:
        raise ValueError("only stock SGD/no decay admitted")
    weights=loop.w_projector
    ids=tuple(loop.token_ids);eos=loop.token_to_col[eos_token_id]
    norms=source_norms.detach().clone().cpu()
    if norms.shape!=(len(ids),):raise ValueError("source norm shape mismatch")
    q=reference_basis((features if reference_features is None else reference_features).to(weights.device))
    if transaction_mode=="compact":
        if preview_mode!="exact_summary":raise ValueError("compact transaction requires exact summary")
        from .native_compact_margin_transaction import CompactMarginTransaction
        guard=CompactMarginTransaction(weights,features,targets,eos)
    elif transaction_mode=="full":guard=CoupledMarginGuard(weights,features,targets,eos)
    else:raise ValueError("unapproved score transaction mode")
    guard_q=reference_basis(guard.x) if direction_policy=="slab" else None
    original_learn=sl.SpikingLanguageLoop.learn;original_update=sl._update_projector
    rows=[];active=None
    def learn(owner,out,target_token,token_ids=None,task_modulation=1.,modulators=None):
        nonlocal active
        if owner is not loop or active is not None:raise RuntimeError("foreign/reentrant local credit")
        pred=sl._PREDICTIONS.get(owner)
        if pred is None or pred[0] is not out or tuple(owner.token_ids)!=ids:
            raise RuntimeError("missing actual native pending prediction or inventory drift")
        active=dict(target=owner.token_to_col[int(target_token)],scores=pred[2].detach().clone(),
                    tick_ids=[f.tick_id for f in out.zone_event_frames],call_count=0)
        try:
            result=original_learn(owner,out,target_token,token_ids,task_modulation,modulators)
            if bool(result.get("updated"))!=(active["call_count"]==1):
                raise RuntimeError("native scored-credit call mismatch")
            rows.append(dict(target_token=int(target_token),ticks=active["tick_ids"],
                             native_status=result.get("loss_status"),actual_call=active["call_count"],
                             local=active.get("local"),native_updated=bool(result.get("updated"))))
            return result
        finally:active=None
    def update(w,features,error,gain,**kwargs):
        if active is None or w is not loop.w_projector or tuple(loop.token_ids)!=ids or active["call_count"]:
            raise RuntimeError("unscoped/duplicate native projector credit")
        if kwargs.get("optimizer","sgd")!="sgd" or kwargs.get("weight_decay",0.)!=0.:
            raise RuntimeError("unsupported optimizer")
        computed=(features.to(w)@w).to(active["scores"])
        if not torch.allclose(computed,active["scores"],atol=2e-6,rtol=2e-6):
            raise RuntimeError("actual native score receipt mismatch")
        active["call_count"]+=1
        r=coupled_local_delta(w,features,active["scores"],active["target"],eos,gain=float(gain),
                  anchor_norms=norms,guard=guard,q=q,cap=cap,blend=blend,
                  content_margin=content_margin,stop_margin=stop_margin,direction_policy=direction_policy,guard_q=guard_q,preview_mode=preview_mode)
        active["local"]=r
        return r["requested_delta_norm"],r["actual_delta_norm"]
    sl.SpikingLanguageLoop.learn=learn;sl._update_projector=update
    try:
        yield rows
        summary.update(guard.check(loop.w_projector),reference_rank=q.shape[1],blend=float(blend))
        if direction_policy=="slab":summary["direction_policy"]=direction_policy
    finally:
        sl.SpikingLanguageLoop.learn=original_learn;sl._update_projector=original_update
