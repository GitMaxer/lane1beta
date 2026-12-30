"""Experimental native local credit reallocation, informed by V625/V675.

Actual pending physical SLL credit and full native vocabulary only. Reallocate
the norm budget of one stock rank-one SGD credit into target/rival margins.
Protect currently positive margins on prior *actual teacher* feature rows.
No inference rule, output suppression, held-out rows or external fitting.
"""
from __future__ import annotations
from contextlib import contextmanager
import math,time
import torch
from ziwago.cortex import spiking_language as sl
from ziwago.organism.trainer_handoff import data_sha256


@torch.no_grad()
def waterfill(scores,target,norm,budget,margin=.10):
    """Minimum squared l2 per-column coefficient for requested target margin;
    bound by stock total norm. Exact top-rival set over the full vocabulary."""
    if (scores.ndim!=1 or not 0<=target<len(scores) or len(scores)<2
            or not math.isfinite(norm)or norm<=0 or not math.isfinite(budget)or budget<0
            or not 0<margin<=1 or not bool(torch.isfinite(scores).all())):
        raise ValueError("invalid native rank-one competition")
    s=scores.double();b=((float(margin)-s[target]+s)/norm).clamp(min=0);b[target]=0
    positive=b[b>0];h=torch.zeros_like(s)
    if len(positive):
        u=positive.sort(descending=True).values
        z=u.cumsum(0)/torch.arange(2,2+len(u),dtype=u.dtype,device=u.device)
        active=int((u>z).sum())
        if active:
            top=float(z[active-1]);h=-torch.clamp(b-top,min=0);h[target]=top
    pre=float(h.norm());factor=min(1.,budget/max(pre,1e-30))
    return h*factor,dict(requested_unbounded_norm=pre,stock_budget=budget,waterfill_scale=factor,
                          active_rivals=int((h<0).sum()),target_coeff=float(h[target])*factor)


@torch.no_grad()
def guarded_scale(old_scores, labels, projected, h, floor=.05,tolerance=2e-6):
    """For alpha≥0, exact affine margins on previous physical feature rows.
    Positive prior winners protected to min(measured gap, floor); already
    wrong rows impose no false claim of learned knowledge.
    """
    if old_scores.ndim!=2 or labels.shape!=(len(old_scores),) or projected.shape!=(len(labels),) or h.shape!=(old_scores.shape[1],):
        raise ValueError("invalid historical margin geometry")
    if len(labels)==0:return 1.,torch.empty(0,dtype=torch.float64),torch.empty(0,dtype=torch.bool)
    if not bool(torch.isfinite(old_scores).all() and torch.isfinite(projected).all() and torch.isfinite(h).all()):
        raise ValueError("nonfinite historical geometry")
    s=old_scores.double();i=torch.arange(len(labels),device=s.device);y=labels.to(s.device)
    gaps=s[i,y,None]-s;gaps[i,y]=torch.inf;min_gap=gaps.min(1).values
    positive=min_gap>0.;floors=torch.minimum(min_gap,torch.full_like(min_gap,floor))
    slope=projected.double()[:,None]*(h[y,None]-h[None,:])
    adverse=(slope<0)&positive[:,None]
    allowed=torch.where(adverse,(gaps-floors[:,None]+tolerance)/(-slope).clamp_min(1e-30),torch.inf)
    alpha=min(1.,max(0.,float(allowed.min())))
    return alpha,floors,positive


def gaps(scores,y):
    s=scores.double();idx=torch.arange(len(s),device=s.device)
    a=s[idx,y];others=s.clone();others[idx,y]=-torch.inf
    return a-others.max(dim=1).values


class CreditPolicy:
    """One native owner, persist only actual prior teacher rows across waves.
    Review-only research hook; no policy installed outside context.
    """
    def __init__(self,mode,cap=64,*,freeze_history=False,guard_impl="dense",audit_dense_limit=0,dose=1.0):
        if guard_impl not in ("dense","sparse"):raise ValueError("invalid guard implementation")
        if mode not in ("stock","waterfill","guarded_waterfill","diagnostic_zero") or not 1<=cap<=256:raise ValueError("invalid credit policy")
        if type(dose) not in (float,int) or not math.isfinite(dose) or not ((mode=='diagnostic_zero' and dose==0) or (mode!='diagnostic_zero' and 0<dose<=1 and (dose==1 or mode=='waterfill'))):
            raise ValueError("invalid bounded waterfill dose")
        self.dose=float(dose);self.mode=mode;self.cap=cap;self.history=[];self.receipts=[];self.freeze_history=freeze_history;self.guard_impl=guard_impl;self.audit_dense_limit=int(audit_dense_limit);self.audit_dense_count=0

    @contextmanager
    def scope(self,loop,eos_id):
        if loop.projector_optimizer!="sgd"or loop.projector_weight_decay!=0. or not loop.projector_updates_enabled:
            raise ValueError("native SGD without decay must be enabled")
        ids=tuple(loop.token_ids);eos=loop.token_to_col[eos_id]
        old_learn=sl.SpikingLanguageLoop.learn;old_update=sl._update_projector
        active=None;history_start=len(self.history);receipts_start=len(self.receipts)
        def learn(owner,out,target_token,token_ids=None,task_modulation=1.,modulators=None):
            nonlocal active
            if owner is not loop or active is not None:raise RuntimeError("foreign/nested credit")
            pending=sl._PREDICTIONS.get(owner)
            if pending is None or pending[0] is not out or tuple(owner.token_ids)!=ids:raise RuntimeError("missing exact native pending credit")
            active=dict(target=int(target_token),ticks=[f.tick_id for f in out.zone_event_frames],scores=pending[2].detach().clone(),calls=0)
            try:
                result=old_learn(owner,out,target_token,token_ids,task_modulation,modulators)
                if active["calls"]!=int(bool(result.get("updated"))):raise RuntimeError("native update count discrepancy")
                self.receipts.append(dict(target=active["target"],ticks=active["ticks"],native_updated=bool(result.get("updated")),
                    loss_status=result.get("loss_status"),local=active.get("local"),native=result))
                return result
            finally:active=None
        @torch.no_grad()
        def update(weights,features,error,gain,**kwargs):
            if active is None or active["calls"] or weights is not loop.w_projector or tuple(loop.token_ids)!=ids:
                raise RuntimeError("unbound native local write")
            if kwargs.get("optimizer","sgd")!="sgd"or kwargs.get("weight_decay",0.)!=0.:raise RuntimeError("unsupported optimizer")
            x=features.detach().to(weights);scores=x@weights
            if not torch.allclose(scores,active["scores"].to(scores),atol=2e-6,rtol=2e-6):raise RuntimeError("native score reconstruction")
            if len(self.history)>=self.cap and not self.freeze_history:raise ValueError("prior teacher receipt capacity")
            active["calls"]+=1;target=loop.token_to_col[active["target"]];norm=float(x.double().norm());direction=x.double()/norm
            budget=float(gain)*norm*float(error.double().norm())
            old_margin=float(gaps(scores[None,:],torch.tensor([target],device=scores.device))[0])
            eos_gap=float(scores[eos]-scores[target]) if target!=eos else float(old_margin)
            hist_x=torch.stack([r[0]for r in self.history]).to(weights) if self.history else torch.empty((0,x.numel()),dtype=x.dtype,device=x.device)
            hist_y=torch.tensor([r[1]for r in self.history],dtype=torch.long,device=weights.device)
            # Recompute actual current full-vocab margins on prior received
            # physical rows; these are not claimed current physiology.
            hist_scores=hist_x@weights
            hist_gap=gaps(hist_scores,hist_y)
            if self.mode=="stock":
                requested,applied=old_update(weights,features,error,gain,**kwargs)
                cert=dict(stock_budget=budget,alpha=1.,active_rivals=len(scores)-1,rounded_rejected=False)
                changed_columns=None  # stock dense work, not measured rounded changed-column count
            else:
                h,cert=waterfill(scores,target,norm,budget)
                if self.dose!=1.:
                    cert.update(dose=self.dose,pre_dose_norm=float(h.norm()),pre_dose_target_coeff=cert['target_coeff'])
                    h=h*self.dose
                    cert['target_coeff']*=self.dose
                projected=hist_x.double()@direction
                admit=guarded_scale
                if self.guard_impl=="sparse":
                    from sparse_guarded import sparse_guarded_scale
                    admit=sparse_guarded_scale
                if self.mode=="guarded_waterfill":
                    started=time.perf_counter();alpha,floors,positive=admit(hist_scores,hist_y,projected,h);elapsed=time.perf_counter()-started;cert['guard_arithmetic_seconds']=elapsed
                    if self.guard_impl=="sparse" and len(hist_y) and self.audit_dense_count<self.audit_dense_limit:
                        started=time.perf_counter();a0,f0,p0=guarded_scale(hist_scores,hist_y,projected,h);dense_elapsed=time.perf_counter()-started
                        if a0!=alpha or not torch.equal(f0,floors)or not torch.equal(p0,positive):raise RuntimeError('exact dense/sparse actual guard shadow disagreement')
                        cert['actual_dense_shadow']=dict(exact=True,dense_seconds=dense_elapsed,sparse_seconds=elapsed,witness_rows=len(hist_y));self.audit_dense_count+=1
                else:alpha,floors,positive=1.,None,None
                h*=alpha;cols=torch.where(h!=0)[0];old=weights[:,cols].clone()
                if len(cols):
                    candidate=(old.double()+direction[:,None]*h[cols][None,:]).to(weights)
                    weights[:,cols]=candidate
                    actual=float((candidate-old).double().norm())
                else:actual=0.
                requested=float(h.norm());applied=actual;rounded_rejected=False
                # Actual rounded W re-check of every full-vocabulary prior
                # positive winner, rather than only fixed pair competitors.
                if (actual>budget*self.dose+2e-6 or (positive is not None and bool(positive.any()) and
                    bool(((gaps(hist_x@weights,hist_y)[positive]<floors[positive]-4e-6) | (gaps(hist_x@weights,hist_y)[positive]<=0)).any()))):
                    weights[:,cols]=old;applied=0.;rounded_rejected=True
                changed_columns=int((weights[:,cols]!=old).any(dim=0).sum()) if len(cols)else 0
                cert.update(alpha=alpha,rounded_rejected=rounded_rejected,actual_norm=applied)
            after=x@weights;hist_post=gaps(hist_x@weights,hist_y)
            if not self.freeze_history:self.history.append((x.cpu().clone(),target))
            active["local"]=dict(feature=x.cpu().tolist(),feature_sha=data_sha256(x.cpu()),target=active["target"],
                   target_col=target,eos_col=eos,gain=float(gain),pre_score_sha=data_sha256(scores.cpu()),post_score_sha=data_sha256(after.cpu()),pre_margin=old_margin,post_margin=float(gaps(after[None,:],torch.tensor([target],device=after.device))[0]),
                   pre_role_gap=eos_gap,post_role_gap=float(after[eos]-after[target])if target!=eos else float(gaps(after[None,:],torch.tensor([target],device=after.device))[0]),
                   previous_rows=len(hist_y),previous_positive=int((hist_gap>0).sum()),previous_positive_retained=int(((hist_gap>0)&(hist_post>0)).sum()),
                   requested_norm=requested,applied_norm=applied,changed_columns=changed_columns,certificate=cert)
            return requested,applied
        sl.SpikingLanguageLoop.learn=learn;sl._update_projector=update
        try:yield
        except BaseException:
            del self.history[history_start:];del self.receipts[receipts_start:]
            raise
        finally:sl.SpikingLanguageLoop.learn=old_learn;sl._update_projector=old_update
