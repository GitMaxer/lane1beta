"""Experimental actual native projector-only STOP/CONTINUE local credit.

Scoped to one disposable owner and its real latest prediction receipt. Native
SLL learn() still consumes the original prediction and computes physiological
credit; only the rank-one projector update is replaced. No output control,
external target routing, synthetic event, or forced EOS. Target labels enter
only actual supervised source/replay learning.
"""
from __future__ import annotations
from contextlib import contextmanager
import math
import torch
from ziwago.cortex import spiking_language as sl

@torch.no_grad()
def local_split_delta(weights,read,scores,target,eos,*,gain,anchor_norms,cap=1.25,content_margin=.1,stop_margin=.1,guard=None,mode="both",orthogonal=None,audit_support=False,competition=None,freeze_eos=False):
    if (weights.ndim!=2 or read.ndim!=1 or scores.ndim!=1 or weights.shape!=(len(read),len(scores))
        or type(target) is not int or type(eos) is not int or not 0<=target<len(scores) or not 0<=eos<len(scores)
        or mode not in ("both","content_only","termination_only") or len(scores)<3 or not 0<gain<=2.5 or not 1<=cap<=2
        or not 0<=content_margin<=1 or not 0<=stop_margin<=1 or anchor_norms.shape!=(len(scores),)
        or not bool(torch.isfinite(read).all() and torch.isfinite(scores).all() and torch.isfinite(anchor_norms).all())):
        raise ValueError("invalid bounded local split geometry")
    if competition is not None and (competition not in ("target","rival","paired","fixed_k","waterfill") or orthogonal is None or mode!="both" or not audit_support):
        raise ValueError("competitive protocol requires full orthogonal teacher audit")
    if type(freeze_eos) is not bool:raise ValueError("EOS freeze must be explicit bool")
    x=read.to(weights)
    x2=float(x.double().square().sum())
    if not math.isfinite(x2) or x2<=1e-12:raise ValueError("nonzero observed feature required")
    s=scores.detach().double()
    original={};applied={};guard_rows=[];orthogonal_rows=[];geometry=None
    if orthogonal is not None:
        if guard is not None:raise ValueError("mutually exclusive old trace rules")
        direction,geometry=orthogonal.project(x)
        slope=geometry["score_slope"]
        step_norm_sq=geometry["residual_norm_sq"]
    else:
        direction=x;slope=x2;step_norm_sq=x2
    def bounded(shortfall):
        return 0. if geometry is not None and geometry["degenerate"] else min(gain,max(0.,shortfall)/slope)
    def change(col,amount):
        if not math.isfinite(amount):raise ValueError("nonfinite local step")
        old=weights[:,col].clone();radius=float(anchor_norms[col])*cap
        if radius<=0 or not math.isfinite(radius):raise ValueError("invalid source column cap")
        if orthogonal is not None:
            g=orthogonal.write(weights,direction,col,amount,radius);orthogonal_rows.append(g)
            if g["changed"]:original[col]=old;applied[col]=g["delta_norm"]
            return float((x.double()*weights[:,col].double()).sum())
        if guard is not None:
            from .native_guarded_local_projector import guarded_column_write
            g=guarded_column_write(weights,x,col,amount,anchor_norms,cap,guard);guard_rows.append(g)
            if g["applied_step"]>0:
                original[col]=old;applied[col]=g["delta_norm"]
            return float((x.double()*weights[:,col].double()).sum())
        proposed=old+amount*x
        norm=float(proposed.double().norm())
        if norm>radius:proposed=proposed*(radius/norm)
        if not bool(torch.isfinite(proposed).all()):raise RuntimeError("local proposal nonfinite")
        original[col]=old
        weights[:,col].copy_(proposed)
        applied[col]=float((proposed-old).double().norm())
        return float((x.double()*proposed.double()).sum())
    support=None
    if audit_support:
        if orthogonal is None:raise ValueError("score support requires orthogonal trace geometry")
        target_bound=orthogonal.score_bounds(weights,x,direction,target,float(anchor_norms[target])*cap)
        rivals=s.clone();rivals[target]=-torch.inf
        if target!=eos:rivals[eos]=-torch.inf
        rival=int(rivals.argmax());rival_score=float(rivals[rival])
        support=dict(target=target,target_bounds=target_bound,fixed_rival=rival,
                 fixed_rival_score=rival_score,content_or_stop_margin_upper=target_bound["upper"]-rival_score)
        if target!=eos:
            eos_bound=orthogonal.score_bounds(weights,x,direction,eos,float(anchor_norms[eos])*cap)
            support.update(eos_bounds=eos_bound,continue_margin_upper=target_bound["upper"]-eos_bound["lower"])
            if competition is not None:
                from .native_competitive_local_projector import rival_support
                rb=orthogonal.score_bounds(weights,x,direction,rival,float(anchor_norms[rival])*cap)
                support.update(rival_bounds=rb,competitive=rival_support(target_bound,rb,float(s[target]),rival_score))
    # All three possible competitive writes form one disposable transaction.
    # Preserve the touched columns and counters if any write/certificate fails.
    plan=None
    if competition in ("fixed_k","waterfill") and target!=eos:
        from .native_waterfill_local_projector import multi_plan
        plan=multi_plan(weights,s,target,eos,direction,geometry,anchor_norms,cap,gain,content_margin,competition,guard_limit=getattr(orthogonal,"dynamic_limit",None))
    saved={}
    if competition is not None:
        cols={target,eos}
        if target!=eos:cols.add(support["fixed_rival"])
        if plan is not None:cols.update(plan["selected_rivals"])
        saved={c:weights[:,c].clone() for c in cols}
        old_count=orthogonal.n_writes;old_drift=orthogonal.max_drift
    try:
        rival_step=0.;competitive_rival=None;after_content=None;after_role=None;all_rival_steps={}
        if target==eos:
            others=s.clone();others[eos]=-torch.inf
            gap=float(s[eos]-others.max())
            a=0. if mode=="content_only" or freeze_eos else bounded(stop_margin-gap)
            new_eos=change(eos,a) if a else float(s[eos])
            after_role=new_eos-float(others.max())
            receipt=dict(role="STOP",target=target,eos=eos,role_margin_before=gap,
                         content_step=0.,eos_step=a)
        else:
            others=s.clone();others[eos]=-torch.inf;others[target]=-torch.inf
            gap=float(s[target]-others.max())
            if competition is not None:
                from .native_competitive_local_projector import competitive_steps
                competitive_rival=int(others.argmax())
                if competitive_rival!=support["fixed_rival"]:raise RuntimeError("actual rival identity drift")
                if plan is not None:
                    a=plan["target_step"];all_rival_steps=plan["rival_steps"]
                    rival_step=all_rival_steps.get(str(competitive_rival),0.)
                else:
                    a,rival_step=competitive_steps(competition,content_margin-gap,slope,gain,degenerate=geometry["degenerate"])
                    if rival_step:all_rival_steps={str(competitive_rival):rival_step}
            else:a=0. if mode=="termination_only" else bounded(content_margin-gap)
            new_target=change(target,a) if a else float(s[target])
            for col,step in all_rival_steps.items():
                others[int(col)]=change(int(col),step)
            after_content=new_target-float(others.max())
            e_gap=new_target-float(s[eos])
            b=0. if mode=="content_only" or freeze_eos else bounded(stop_margin-e_gap)
            new_eos=change(eos,-b) if b else float(s[eos])
            after_role=new_target-new_eos
            receipt=dict(role="CONTINUE",target=target,eos=eos,role_margin_before=e_gap,
                         content_margin_before=gap,content_step=a,eos_step=-b)
        rival_sq=sum(v*v for v in all_rival_steps.values())
        requested_content_sq=step_norm_sq*(receipt["content_step"]**2+rival_sq)
        if competition is not None and requested_content_sq>step_norm_sq*gain**2+1e-10:
            raise RuntimeError("joint content-step budget exceeded")
        receipt.update(mode=mode,freeze_eos=freeze_eos,actual_columns=sorted(original),actual_delta_norm=math.sqrt(sum(v*v for v in applied.values())),
                       requested_delta_norm=math.sqrt(step_norm_sq*(receipt["content_step"]**2+rival_sq+receipt["eos_step"]**2)),
                       guard_rows=guard_rows,orthogonal_geometry=geometry,orthogonal_rows=orthogonal_rows,attainable_support=support,
                       competition=competition,competitive_rival=competitive_rival,rival_step=rival_step,
                       multi_plan=plan,all_rival_steps=all_rival_steps,
                       content_margin_after=after_content,role_margin_after=after_role,
                       content_displacement_requested=math.sqrt(requested_content_sq))
    except Exception:
        if competition is not None:
            for c,w in saved.items():weights[:,c].copy_(w)
            orthogonal.n_writes=old_count;orthogonal.max_drift=old_drift
            if hasattr(orthogonal,"restore_guard_columns"):orthogonal.restore_guard_columns(weights,saved)
        raise
    return receipt

@contextmanager
def scoped_split_projector(loop,eos_token_id,*,cap=1.25,content_margin=.1,stop_margin=.1,protected_features=None,protected_targets=None,mode="both",source_norms=None,orthogonal_features=None,orthogonal_summary=None,retract=False,audit_support=False,competition=None,freeze_eos=False,dynamic_margin_features=None,dynamic_margin_targets=None):
    """Native credit validation remains stock; only actual projector call patched."""
    if eos_token_id not in loop.token_to_col or len(loop.token_ids)!=len(loop.token_to_col):
        raise ValueError("full vocabulary and EOS must be registered")
    if loop.projector_optimizer!="sgd" or loop.projector_weight_decay!=0.:
        raise ValueError("pilot admits only stock SGD/no decay")
    original_learn=sl.SpikingLanguageLoop.learn;original_update=sl._update_projector
    norms=(loop.w_projector.detach().double().norm(dim=0).cpu() if source_norms is None else source_norms.detach().clone().cpu())
    if norms.shape!=(len(loop.token_ids),):raise ValueError("fixed source norm budget mismatch")
    eos=loop.token_to_col[eos_token_id];ids=tuple(loop.token_ids);rows=[];active=None;guard=None;orthogonal=None
    if protected_features is not None:
        from .native_guarded_local_projector import TraceGuard
        guard=TraceGuard(loop.w_projector,protected_features,protected_targets)
    elif protected_targets is not None:raise ValueError("guard features and targets must pair")
    if orthogonal_features is not None:
        if guard is not None:raise ValueError("mutually exclusive trace rules")
        from .native_orthogonal_local_projector import OrthogonalTraceProjector
        if retract:
            from .native_retracted_local_projector import RetractedTraceProjector
            orthogonal=RetractedTraceProjector(loop.w_projector,orthogonal_features)
        elif dynamic_margin_features is not None:
            from .native_dynamic_margin_projector import DynamicMarginTraceProjector
            orthogonal=DynamicMarginTraceProjector(loop.w_projector,orthogonal_features,dynamic_margin_features,dynamic_margin_targets,eos)
        else:orthogonal=OrthogonalTraceProjector(loop.w_projector,orthogonal_features)
    elif orthogonal_summary is not None or retract or audit_support:raise ValueError("orthogonal policy requires features")
    if competition is not None and (orthogonal is None or retract or not audit_support):raise ValueError("competition requires directional old-trace control")
    if (dynamic_margin_features is None)!=(dynamic_margin_targets is None) or (dynamic_margin_features is not None and (orthogonal_features is None or retract)):
        raise ValueError("dynamic margin requires paired directional traces")
    def learn(owner,out,target_token,token_ids=None,task_modulation=1.,modulators=None):
        nonlocal active
        if owner is not loop:raise RuntimeError("split pilot foreign owner")
        if active is not None:raise RuntimeError("reentrant local teacher credit")
        receipt=sl._PREDICTIONS.get(owner)
        if receipt is None or receipt[0] is not out or tuple(owner.token_ids)!=ids:
            raise RuntimeError("missing actual native pending prediction or inventory drift")
        active=dict(target=owner.token_to_col[int(target_token)],scores=receipt[2].detach().clone(),
                    tick_ids=[f.tick_id for f in out.zone_event_frames],call_count=0)
        try:
            result=original_learn(owner,out,target_token,token_ids,task_modulation,modulators)
            if result.get("updated") and active["call_count"]!=1:raise RuntimeError("scored credit missing actual local projector call")
            if not result.get("updated") and active["call_count"]:raise RuntimeError("silent/gated credit updated projector")
            rows.append(dict(target_token=int(target_token),ticks=active["tick_ids"],native_status=result.get("loss_status"),
                             actual_call=active["call_count"],local=active.get("local"),native_updated=bool(result.get("updated"))))
            return result
        finally:active=None
    def update(weights,features,error,gain,**kwargs):
        if active is None or weights is not loop.w_projector or tuple(loop.token_ids)!=ids or active["call_count"]:
            raise RuntimeError("unscoped or duplicate projector credit")
        if kwargs.get("optimizer","sgd")!="sgd" or kwargs.get("weight_decay",0.)!=0.:
            raise RuntimeError("unsupported optimizer in local pilot")
        recomputed=(features.to(weights)@weights).to(active["scores"])
        if not torch.allclose(recomputed,active["scores"],atol=2e-6,rtol=2e-6):
            raise RuntimeError("current local readout not actual native score receipt")
        active["call_count"]+=1
        r=local_split_delta(weights,features,active["scores"],active["target"],eos,gain=float(gain),
                 anchor_norms=norms,cap=cap,content_margin=content_margin,stop_margin=stop_margin,guard=guard,mode=mode,orthogonal=orthogonal,audit_support=audit_support,competition=competition,freeze_eos=freeze_eos)
        active["local"]=r
        return r["requested_delta_norm"],r["actual_delta_norm"]
    sl.SpikingLanguageLoop.learn=learn;sl._update_projector=update
    try:
        yield rows
        if guard is not None:guard.check(loop.w_projector)
        if orthogonal is not None:
            summary=orthogonal.check(loop.w_projector)
            if orthogonal_summary is not None:orthogonal_summary.update(summary)
    finally:
        sl.SpikingLanguageLoop.learn=original_learn;sl._update_projector=original_update
