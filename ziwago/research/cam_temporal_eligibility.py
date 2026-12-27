"""Experimental, receipt-bound multiscale eligibility for native temporal encoder.

Only the actual local temporal-encoder update changes. The forward, current
error, native mesh/router/dendritic/decoder paths, and physical clock do not.
Traces contain only observed source vectors within one owned dwell; no
credit is sent to an eventless frame or a different context.
"""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import torch

_SCOPE=ContextVar('cam_temporal_eligibility',default=None)


@dataclass(frozen=True)
class TemporalCreditPolicy:
    mode:str='instant'
    radius:float=2.
    strength:float=.5
    fast_tau:float=1.
    slow_tau:float=4.
    drift:float=1e-5
    def __post_init__(self):
        if (self.mode not in ('instant','fast','dual','rotated') or any(type(v) not in (int,float) or not math.isfinite(v)
                for v in (self.radius,self.strength,self.fast_tau,self.slow_tau,self.drift))
            or not 0<self.radius<=4 or not 0<=self.strength<=1 or not 0<self.fast_tau<self.slow_tau<=32
            or not 1e-7<=self.drift<=1e-4):raise ValueError('Bounded temporal eligibility policy')


def causal_eligibility(vectors, ticks, mask, tau):
    """Normalized exponentially weighted real source history at each tick."""
    if (vectors.ndim!=2 or vectors.dtype!=torch.float64 or vectors.device.type!='cpu'
        or not 1<=len(vectors)<=256 or len(ticks)!=len(vectors) or len(mask)!=len(vectors)
        or any(type(t) is not int or t<0 for t in ticks) or any(b<=a for a,b in zip(ticks,ticks[1:]))
        or any(type(m) is not bool for m in mask) or not bool(torch.isfinite(vectors).all())
        or type(tau) not in (int,float) or not math.isfinite(tau) or tau<=0):
        raise ValueError('Invalid observed physical eligibility window')
    state=torch.zeros_like(vectors[0]);mass=0.;rows=[];prior=None
    for v,t,event in zip(vectors,ticks,mask,strict=True):
        if prior is not None:
            decay=math.exp(-(t-prior)/tau);state=state*decay;mass*=decay
        if event:
            state=state+v;mass+=1.
            rows.append(state/mass)
        else:
            if bool(torch.count_nonzero(v)):raise ValueError('Eventless forward vector must be zero')
            rows.append(torch.zeros_like(v))
        prior=t
    return torch.stack(rows)


def project(x,Q):
    return x-Q@(Q.T@x) if Q.shape[1] else x


def auxiliary_request(v,credit,ticks,mask,Q,native,policy):
    if (type(policy) is not TemporalCreditPolicy or credit.ndim!=2 or credit.shape[0]!=len(v)
        or credit.dtype!=torch.float64 or not bool(torch.isfinite(credit).all())
        or native.shape!=(v.shape[1],credit.shape[1]) or Q.shape[0]!=v.shape[1]):
        raise ValueError('Mismatched temporal eligibility')
    f=causal_eligibility(v,ticks,mask,policy.fast_tau);s=causal_eligibility(v,ticks,mask,policy.slow_tau)
    ef=f-v;es=s-v
    # Current eventful transpose credit only; trace entries at eventless ticks
    # are exactly zero. Native instantaneous update remains unchanged.
    proposal=project((ef if policy.mode=='fast' else (ef+es)*.5).T@credit,Q)
    n=float(proposal.norm());cap=policy.strength*float(native.norm())
    true=proposal*min(1.,cap/n) if n>1e-14 else torch.zeros_like(native)
    if policy.mode=='instant':chosen=torch.zeros_like(native)
    else:chosen=true
    null_available=True
    if policy.mode=='rotated' and float(true.norm())>1e-14:
        norm=float(true.norm());u=true/norm;chosen=torch.zeros_like(true);null_available=False
        for shift in range(1,true.shape[1]):
            z=true.roll(shift,dims=1);z=z-u*(z*u).sum();size=float(z.norm())
            if size>1e-12:
                chosen=z*(norm/size);null_available=True;break
    return chosen,dict(fast_difference_norm=float(ef.norm()),slow_difference_norm=float(es.norm()),
        cross_timescale_difference_norm=float((f-s).norm()),raw_aux_norm=n,
        true_aux_norm=float(true.norm()),chosen_aux_norm=float(chosen.norm()),
        null_available=null_available,true_chosen_dot=float((true*chosen).sum()),
        eventful_ticks=sum(mask),history_eligible_ticks=sum(m and any(mask[:i]) for i,m in enumerate(mask)))


def bounded_matrix_update(W,W0,native,aux,Q,radius,drift):
    """Source-rounded protected matrix step with native Frobenius request cap."""
    if (W.ndim!=2 or W.dtype not in (torch.float32,torch.float64) or W.device.type!='cpu' or W.numel()>1_000_000
        or W0.shape!=W.shape or W0.dtype!=W.dtype or native.shape!=W.shape or aux.shape!=W.shape
        or Q.ndim!=2 or Q.shape[0]!=W.shape[0] or Q.dtype!=torch.float64
        or not all(bool(torch.isfinite(x).all()) for x in (W,W0,native,aux,Q))
        or not 0<radius<=4 or not 1e-7<=drift<=1e-4
        or Q.shape[1] and not torch.allclose(Q.T@Q,torch.eye(Q.shape[1],dtype=Q.dtype),atol=1e-9,rtol=0)):
        raise ValueError('Invalid protected temporal matrix')
    w=W.double();origin=W0.double();base=w-origin
    if bool((w.abs()>2).any()) or float(base.norm())>radius or float((Q.T@base).norm())>drift:
        raise RuntimeError('Temporal encoder outside admitted budget')
    d=project(native.double()+aux.double(),Q);cap=float(native.double().norm());n=float(d.norm())
    alpha=min(1.,cap/n*(1.-1e-5)) if n>0 else 0.
    aa=float((d*d).sum());bb=float((base*d).sum());cc=float((base*base).sum())-radius*radius
    if aa and alpha and float((base+alpha*d).norm())>radius:
        alpha=min(alpha,max(0.,(-bb+math.sqrt(max(0.,bb*bb-aa*cc)))/aa)*(1.-1e-5))
    # Preserve the native box without coordinatewise clamping a protected step.
    for sign in (-1,1):
        m=sign*d>0
        if bool(m.any()):alpha=min(alpha,float(((2-sign*w[m])/(sign*d[m])).min())*(1.-1e-5))
    candidate=W.clone();s=0.;f=float(base.norm());q=float((Q.T@base).norm())
    for _ in range(32):
        if alpha<=1e-16:alpha=0.;break
        test=(w+alpha*d).to(W);delta=test.double()-w;total=test.double()-origin
        x,y,z=float(delta.norm()),float(total.norm()),float((Q.T@total).norm())
        if x<=cap and y<=radius and z<=drift and bool((test.abs()<=2).all()):
            candidate=test;s=x;f=y;q=z;break
        alpha*=.5
    else:alpha=0.
    return candidate,dict(native_requested_norm=cap,proposal_norm=n,applied_norm=s,final_displacement=f,
        protected_drift=q,radius=radius,scale=alpha,step_cap_met=s<=cap,radius_met=f<=radius,protected_drift_met=q<=drift)


@contextmanager
def temporal_credit_trial(core,*,policy,train_pairs,calibration,training_sha256,anchor_sha256,source_sha256,disposable=False):
    from .cam_fork_credit import _SCOPE as fork
    from .cam_stepwise import _identity
    from .cam_paced_budget import PacedBudget
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    f=fork.get();loop=core.spiking_language_loop
    if (type(policy) is not TemporalCreditPolicy or disposable is not True or _SCOPE.get() is not None
        or f is None or f['core'] is not core or f['manifest']!=training_sha256
        or f['declared_pairs']!=data_sha256([p.__dict__ for p in train_pairs])
        or calibration.get('anchor_sha256')!=anchor_sha256 or calibration.get('source_sha256')!=source_sha256
        or calibration.get('training_sha256')!=training_sha256 or _identity(core)!=anchor_sha256 or runtime_source_sha256()!=source_sha256
        or getattr(core,'_evaluation_depth',0) or core.life.training_active
        or not getattr(loop,'representation_updates_enabled',True) or loop.temporal_encoder.device.type!='cpu'):
        raise ValueError('Exact disposable native temporal scope required')
    require_quiescent_prediction_credit(loop,'temporal eligibility')
    Q=calibration['temporal_basis'].detach().double().cpu().clone();W0=loop.temporal_encoder.detach().clone()
    if Q.ndim!=2 or Q.shape[0]!=W0.shape[0] or not bool(torch.isfinite(Q).all()) or Q.shape[1] and not torch.allclose(Q.T@Q,torch.eye(Q.shape[1],dtype=Q.dtype),atol=1e-9,rtol=0):
        raise ValueError('Invalid old TRAIN vector basis')
    pace=PacedBudget([len(p.response_ids)+1 for p in train_pairs],f['plan'])
    rows=[];visited=set();state=dict(core=core,loop=loop,fork=f,policy=policy,Q=Q,W0=W0,pace=pace,rows=rows,visited=visited)
    token=_SCOPE.set(state);summary=dict(mode=policy.mode,protected_rank=Q.shape[1],rows=rows)
    try:
        yield summary
        require_quiescent_prediction_credit(loop,'temporal eligibility completion')
        if visited!={(r['pair_index'],r['position']) for r in f['rows'] if r['updated']} or f['pending'] is not None or not f['admitted'] or runtime_source_sha256()!=source_sha256:
            raise RuntimeError('Incomplete native temporal receipt ledger')
        d=loop.temporal_encoder.double()-W0.double()
        summary.update(final_displacement=float(d.norm()),final_protected_drift=float((Q.T@d).norm()))
        if summary['final_displacement']>policy.radius or summary['final_protected_drift']>policy.drift:raise RuntimeError('Temporal final cap exceeded')
    finally:_SCOPE.reset(token)


def temporal_update_if_scoped(loop,out,logits,vector_bins,population_ticks,latent_credit,event_frames,event_mask,native_update,gain):
    s=_SCOPE.get()
    if s is None or s['loop'] is not loop:return None
    from ziwago.organism.trainer_handoff import data_sha256
    from .cam_paced_budget import paced_radius
    f=s['fork'];pending=f['pending']
    if (pending is None or pending[0] is not out or not f['admitted'] or not s['core'].life.training_active
        or getattr(s['core'],'_evaluation_depth',0) or not getattr(loop,'representation_updates_enabled',True)):
        raise RuntimeError('Temporal credit outside exact owned native event')
    row=pending[1];slot=(row['pair_index'],row['position']);ticks=tuple(x.tick_id for x in event_frames)
    if (slot in s['visited'] or row['error_observed'] is not True or row['native_event'] is not True
        or data_sha256(logits)!=row['raw_logits_sha256'] or ticks!=tuple(row['physical_tick_ids'])
        or ticks!=loop.last_mesh_vector_tick_ids or len(event_mask)!=len(ticks) or not all(type(m) is bool for m in event_mask)
        or not any(event_mask) or not math.isfinite(gain) or gain<=0):
        raise RuntimeError('Temporal forward identity mismatch')
    # Reconstruct the exact pre-update vector frames from actual native
    # population rows and existing live mesh encoder, not synthetic features.
    v=torch.stack([x@loop.mesh_vector_encoder for x in population_ticks])
    pooled=torch.nn.functional.adaptive_avg_pool1d(v.T.unsqueeze(0),loop.temporal_bins).squeeze(0).T.contiguous()
    if not torch.equal(pooled,vector_bins):raise RuntimeError('Temporal native vector frame reconstruction mismatch')
    credit=loop._temporal_bin_credit_to_ticks(latent_credit,len(v)).double()*float(gain)/float(loop.temporal_bins)
    native=native_update.double()*float(gain)
    p=s['policy'];Q=s['Q'];W=loop.temporal_encoder
    aux,auxrow=auxiliary_request(v.double(),credit,ticks,event_mask,Q,native,p)
    ordinal,total=s['pace'].observe(slot);radius=paced_radius(p.radius,ordinal,total)
    result,receipt=bounded_matrix_update(W,s['W0'],native,aux,Q,radius,p.drift)
    s['visited'].add(slot);receipt.update(**auxrow,pair_index=slot[0],position=slot[1],ordinal=ordinal,total=total,
        physical_tick_ids=list(ticks),source_mask=list(event_mask),source_sha256=data_sha256(v),raw_logits_sha256=row['raw_logits_sha256'])
    s['rows'].append(receipt)
    return result
