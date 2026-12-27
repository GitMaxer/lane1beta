"""Experimental native training-only shared-axis projector credit.

The actual forward, local CE/contrast error and cortical/mesh transpose
credit are unchanged. Only the owned, eventful projector update is bounded
or augmented. No axis is used at inference. Small disposable CPU fixtures.
"""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from collections import Counter
import math
import torch

_SCOPE=ContextVar('cam_axis_credit',default=None)


@dataclass(frozen=True)
class AxisCreditPolicy:
    mode:str='base'
    radius:float=2.
    strength:float=.5
    margin:float=.15
    temperature:float=.5
    protected_drift:float=1e-5
    balance_strength:float=.5
    balance_temperature:float=.5
    joint_strength:float=.5
    joint_margin:float=.05
    repetitions:int=1
    pace:str='flat'
    def __post_init__(self):
        if (self.mode not in ('base','protected','aligned','rotated','balanced','balance_rotated','joint','joint_rotated','joint_memory','joint_memory_rotated')
            or self.pace not in ('flat','linear') or (self.pace=='linear' and self.mode=='base')
            or type(self.repetitions) is not int or not 1<=self.repetitions<=3
            or any(type(v) not in (int,float) or not math.isfinite(v) for v in (self.radius,self.strength,self.margin,self.temperature,self.protected_drift,self.balance_strength,self.balance_temperature,self.joint_strength,self.joint_margin))
            or not 0<self.radius<=4 or not 0<=self.strength<=1 or not 0<=self.margin<=2 or not .1<=self.temperature<=2
            or not 1e-7<=self.protected_drift<=1e-4 or not 0<=self.balance_strength<=1 or not .1<=self.balance_temperature<=2 or not 0<=self.joint_strength<=1 or not 0<=self.joint_margin<=2):
            raise ValueError('Bounded shared-axis credit policy')


def orthogonal(x,Q):
    return x-Q@(Q.T@x) if Q.shape[1] else x


def protected_axes(axis,Q):
    """Same norm in free complement; rotation additionally orthogonal to true axis."""
    u=orthogonal(axis,Q);n=float(u.norm())
    if n<=1e-12:return torch.zeros_like(u),torch.zeros_like(u)
    unit=u/n
    for shift in range(1,len(axis)):
        v=orthogonal(axis.roll(shift),Q);v=v-unit*torch.dot(v,unit);m=float(v.norm())
        if m>1e-12:return u,v*(n/m)
    return u,torch.zeros_like(u)


def bounded_delta(weights,origin,read,error,gain,Q,aux,policy,*,progress=None):
    """Compute one proposed source-dtype rounded update, no owner mutation.

    All treatments have the same *per-step* bound (the native SGD request
    at that actual event) and final wave displacement ball. For protection
    arms the total update also preserves the declared old frozen feature
    subspace to an explicit numerical drift tolerance.
    """
    if (type(policy) is not AxisCreditPolicy or weights.ndim!=2 or weights.device.type!='cpu'
        or weights.dtype not in (torch.float32,torch.float64) or weights.numel()>1_000_000
        or origin.shape!=weights.shape or origin.dtype!=weights.dtype or origin.device!=weights.device
        or read.shape!=(weights.shape[0],) or error.shape!=(weights.shape[1],)
        or Q.ndim!=2 or Q.shape[0]!=weights.shape[0] or Q.dtype!=torch.float64
        or aux.shape!=weights.shape or type(gain) not in (int,float) or not math.isfinite(gain) or gain<=0
        or not all(bool(torch.isfinite(v).all()) for v in (weights,origin,read,error,Q,aux))):
        raise ValueError('Invalid native projector update geometry')
    if policy.pace=='linear':
        from .cam_paced_budget import paced_radius
        if type(progress) is not tuple or len(progress)!=2:raise ValueError('Exact pacing progress required')
        radius=paced_radius(policy.radius,*progress)
    else:
        if progress is not None:raise ValueError('Progress must not change flat budget')
        radius=policy.radius
    W=weights.double();base=origin.double();x=read.double();e=error.double()
    if Q.shape[1] and not torch.allclose(Q.T@Q,torch.eye(Q.shape[1],dtype=Q.dtype),atol=1e-9,rtol=0):
        raise ValueError('Protection basis must be orthonormal')
    protect=policy.mode!='base'
    if (not protect and Q.shape[1]) or (policy.mode in ('base','protected') and bool(torch.count_nonzero(aux))):
        raise ValueError('Invalid protection/auxiliary mode')
    baseline=gain*torch.outer(x,e);cap=float(baseline.norm())
    raw=gain*torch.outer(orthogonal(x,Q),e)+aux.double()
    before=W-base;before_norm=float(before.norm())
    before_drift=float((Q.T@before).norm()) if Q.shape[1] else 0.
    if before_norm>radius or before_drift>policy.protected_drift:
        raise RuntimeError('Existing projector exceeds declared final budget')
    requested=float(raw.norm());scale=min(1.,cap/requested*(1.-1e-5)) if requested>0 else 0.
    # Max scalar in the final displacement ball (convex quadratic).
    aa=float((raw*raw).sum());bb=float((before*raw).sum());cc=before_norm**2-radius**2
    if aa>0 and scale>0 and float((before+scale*raw).norm())>radius:
        disc=max(0.,bb*bb-aa*cc)
        root=(-bb+math.sqrt(disc))/aa
        scale=min(scale,max(0.,root)*(1.-1e-5))
    candidate=weights.clone();step=0.;final=before_norm;drift=before_drift
    for _ in range(24):
        if scale<=1e-16:scale=0.;break
        proposed=(W+scale*raw).to(weights)
        d=proposed.double()-W;total=proposed.double()-base
        s=float(d.norm());f=float(total.norm());p=float((Q.T@total).norm()) if Q.shape[1] else 0.
        if bool(torch.isfinite(proposed).all()) and s<=cap and f<=radius and p<=policy.protected_drift:
            candidate=proposed;step=s;final=f;drift=p;break
        scale*=.5
    else:scale=0.
    receipt=dict(native_requested_norm=cap,proposal_norm=requested,auxiliary_requested_norm=float(aux.double().norm()),
        applied_norm=step,final_displacement=final,protected_drift=drift,scale=scale,
        nonzero_projector_step=step>0,step_cap_met=step<=cap,wave_radius_met=final<=policy.radius,
        protected_drift_met=drift<=policy.protected_drift)
    if progress is not None:
        receipt.update(pace_ordinal=progress[0],pace_total=progress[1],pace_radius=radius,
                       pace_radius_met=final<=radius,prior_displacement=before_norm,
                       unused_radial_capacity=policy.radius-radius)
    return candidate,receipt


@contextmanager
def axis_credit_trial(core,*,policy,train_pairs,fork_indices,calibration,training_sha256,anchor_sha256,source_sha256,disposable=False):
    from .cam_stepwise import _identity
    from .cam_fork_credit import _SCOPE as fork_scope
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    loop=core.spiking_language_loop;f=fork_scope.get()
    if (disposable is not True or type(policy) is not AxisCreditPolicy or _SCOPE.get() is not None
        or getattr(core,'_evaluation_depth',0) or core.life.training_active or f is None or f['core'] is not core
        or f['manifest']!=training_sha256 or f['declared_pairs']!=data_sha256([p.__dict__ for p in train_pairs])
        or calibration.get('anchor_sha256')!=anchor_sha256 or calibration.get('source_sha256')!=source_sha256
        or calibration.get('training_sha256')!=training_sha256 or _identity(core)!=anchor_sha256 or runtime_source_sha256()!=source_sha256
        or loop.w_projector.device.type!='cpu' or loop.w_projector.numel()>1_000_000
        or getattr(loop,'projector_optimizer','sgd')!='sgd' or float(getattr(loop,'projector_weight_decay',0.0))!=0.
        or not getattr(loop,'projector_updates_enabled',True)):
        raise ValueError('Require exact disposable previously calibrated native SGD wave')
    require_quiescent_prediction_credit(loop,'axis projector credit')
    D=loop.w_projector.shape[0]
    axis=calibration['axis'].detach().to(device='cpu',dtype=torch.float64).clone()
    Q=calibration['basis'].detach().to(device='cpu',dtype=torch.float64).clone()
    if (axis.shape!=(D,) or Q.ndim!=2 or Q.shape[0]!=D or not bool(torch.isfinite(axis).all() and torch.isfinite(Q).all())
        or not (abs(float(axis.norm())-1.)<1e-9 or float(axis.norm())<=1e-12)
        or Q.shape[1] and not torch.allclose(Q.T@Q,torch.eye(Q.shape[1],dtype=Q.dtype),atol=1e-9,rtol=0)):
        raise ValueError('Calibration geometry invalid')
    if policy.mode=='base':Q=Q[:,:0]
    u,v=protected_axes(axis,Q)
    slots={};keys={};counts=Counter();lookup={(tuple(r['stop_ids']),tuple(r['go_ids'])):r for r in calibration['pairs']}
    if len(lookup)!=len(calibration['pairs']):raise ValueError('Repeated train calibration pair')
    for a,b in fork_indices:
        p,g=train_pairs[a],train_pairs[b];key=(tuple(p.stimulus_ids),tuple(g.stimulus_ids))
        if key not in lookup:raise ValueError('Training pair missing exact train-only calibration')
        counts[key]+=1
        r=lookup[key];pos=len(p.response_ids);cont=int(g.response_ids[pos])
        if r['cont']!=cont or tuple(r['prefix'])!=tuple(p.response_ids):raise ValueError('Calibration target geometry mismatch')
        mid=r['midpoint']
        if mid is not None:
            mid=mid.detach().to(device='cpu',dtype=torch.float64).clone()
            if mid.shape!=(D,) or not bool(torch.isfinite(mid).all()) or not math.isfinite(r['scale']) or r['scale']<.1:raise ValueError('Invalid calibrated midpoint')
        # Phase XII extends the earlier train-only calibration with both
        # actual observed features. Legacy XI calibration may omit them
        # for the earlier modes. A balance request requires both or abstains.
        stop,go=r.get('stop_read'),r.get('go_read')
        if (stop is None)!=(go is None):raise ValueError('Incomplete paired calibration')
        if stop is not None:
            stop=stop.detach().to(device='cpu',dtype=torch.float64).clone()
            go=go.detach().to(device='cpu',dtype=torch.float64).clone()
            if (stop.shape!=(D,) or go.shape!=(D,) or not bool(torch.isfinite(stop).all() and torch.isfinite(go).all())
                or mid is None or not torch.equal((stop+go)*.5,mid)):raise ValueError('Paired midpoint does not match observed coordinates')
        if policy.mode in ('balanced','balance_rotated','joint','joint_rotated','joint_memory','joint_memory_rotated') and mid is not None and stop is None:
            raise ValueError('Balance needs both genuinely observed training coordinates')
        refdiff=stop-go if stop is not None else None
        for index,sign,partner in ((a,1,go),(b,-1,stop)):
            slots[(index,pos)]=(sign,cont,mid,float(r['scale']),partner,refdiff)
            keys[(index,pos)]=key
    if len(slots)!=2*len(lookup)*policy.repetitions or set(counts)!=set(lookup) or any(v!=policy.repetitions for v in counts.values()):raise ValueError('Incomplete training calibration usage')
    from .cam_pair_memory import PairMemory
    from .cam_paced_budget import PacedBudget
    pace=PacedBudget([len(p.response_ids)+1 for p in train_pairs],f['plan']) if policy.pace=='linear' else None
    s=dict(pace=pace,memory=PairMemory() if policy.mode in ('joint_memory','joint_memory_rotated') else None,keys=keys,core=core,loop=loop,fork=f,policy=policy,axis=axis,Q=Q,u=u,rotated=v,slots=slots,rows=[],
           visited=set(),origin=loop.w_projector.detach().clone(),token_ids=tuple(loop.token_ids))
    token=_SCOPE.set(s)
    summary=dict(mode=policy.mode,axis_norm=float(axis.norm()),protected_rank=Q.shape[1],effective_axis_norm=float(u.norm()),
                 rotated_norm=float(v.norm()),axis_rotation_dot=float(u@v),rows=s['rows'])
    if pace is not None:summary.update(pace=policy.pace,pace_total=pace.total)
    try:
        yield summary
        require_quiescent_prediction_credit(loop,'axis projector completion')
        observed={(r['pair_index'],r['position']) for r in f['rows'] if r['updated']}
        if (s['visited']!=observed or tuple(loop.token_ids)!=s['token_ids'] or runtime_source_sha256()!=source_sha256
            or not f['admitted'] or f['pending'] is not None):
            raise RuntimeError('Axis projector update ledger incomplete')
        d=loop.w_projector.double()-s['origin'].double()
        summary.update(final_displacement=float(d.norm()),final_protected_drift=float((Q.T@d).norm()) if Q.shape[1] else 0.,
                       nonzero_steps=sum(r['nonzero_projector_step'] for r in s['rows']),
                       auxiliary_events=sum(r['auxiliary_requested_norm']>0 for r in s['rows']),
                       balance_events=sum(r['balance'] is not None and r['balance']['auxiliary_norm']>0 for r in s['rows']),
                       joint_events=sum(r['joint'] is not None and r['joint']['chosen_auxiliary_norm']>0 for r in s['rows']))
        if summary['final_displacement']>policy.radius or summary['final_protected_drift']>policy.protected_drift:raise RuntimeError('Final axis budget exceeded')
    except BaseException:
        from ziwago.cortex.spiking_language import _PREDICTIONS
        _PREDICTIONS.pop(loop,None)
        raise
    finally:_SCOPE.reset(token)


def axis_update_if_scoped(loop,read,error,logits,out,gain,*,optimizer,weight_decay):
    s=_SCOPE.get()
    if s is None or s['loop'] is not loop:return None
    from ziwago.organism.trainer_handoff import data_sha256
    f=s['fork'];pending=f['pending']
    if (pending is None or pending[0] is not out or not f['admitted'] or not s['core'].life.training_active
        or getattr(s['core'],'_evaluation_depth',0) or optimizer!='sgd' or weight_decay!=0. or tuple(loop.token_ids)!=s['token_ids']):
        raise RuntimeError('Axis update outside exact latest owned native training receipt')
    row=pending[1];slot=(row['pair_index'],row['position'])
    if (slot in s['visited'] or row['error_observed'] is not True or row['native_event'] is not True
        or data_sha256(logits)!=row['raw_logits_sha256']):raise RuntimeError('Native forward credit identity mismatch')
    p=s['policy'];W=loop.w_projector;axis=s['axis'];Q=s['Q'];aux=torch.zeros_like(W,dtype=torch.float64)
    gate=0.;slope=0.;gap=None;balance=None;extra=None;axis_requested_norm=0.;joint=None;joint_rows=None
    pair_mid=pair_live_diff=pair_ref=None;before_w=None;pair_cols=None;memory_row=None
    if slot in s['slots']:
        sign,cont,mid,scale,partner,refdiff=s['slots'][slot]
        eos=loop.token_to_col[s['core'].eos_token_id];c=loop.token_to_col[cont]
        if row['target']!= (s['core'].eos_token_id if sign==1 else cont):raise RuntimeError('Axis target differs from supervised fork')
        pair_cols=(eos,c)
        if mid is not None:
            gap=float(sign*(logits[eos].double()-logits[c].double()))
            if p.mode in ('aligned','rotated','balanced','balance_rotated'):
                gate=max(0.,min(1.,float(sign*torch.dot(read.double()-mid,axis))/scale))
                slope=float(torch.sigmoid(torch.tensor((p.margin-gap)/p.temperature,dtype=torch.float64)))
                u=s['rotated'] if p.mode=='rotated' else s['u']
                amp=gain*p.strength*gate*slope*min(1.,float(read.double().norm()))
                aux[:,eos]=amp*u;aux[:,c]=-amp*u
                axis_requested_norm=float(aux.norm())
            if partner is not None:
                from .cam_pair_balance import midpoint_request
                before_w=W[:,eos].double()-W[:,c].double()
                pair_ref=refdiff
                # Same diagnostic on controls without a balance request.
                extra,balance,pair_mid,pair_live_diff=midpoint_request(read.double(),partner,refdiff,before_w,Q,
                    sign=sign,gain=gain,strength=p.balance_strength if p.mode in ('balanced','balance_rotated') else 0.,
                    temperature=p.balance_temperature,rotated=p.mode=='balance_rotated')
                balance.update(reference_h_before=float(mid@before_w),cached_partner_sha256=data_sha256(partner),
                               reference_difference_sha256=data_sha256(refdiff),live_read_sha256=data_sha256(read))
                if p.mode in ('balanced','balance_rotated'):
                    aux[:,eos]+=extra;aux[:,c]-=extra
                if p.mode in ('joint','joint_rotated','joint_memory','joint_memory_rotated'):
                    from .cam_pair_joint import joint_request
                    # Solve relative to the *unrounded projected native base
                    # proposal*, not a separately installed patch. The total
                    # request will be clipped/rounded by bounded_delta.
                    base=gain*torch.outer(orthogonal(read.double(),Q),error.double())
                    w_base=before_w+base[:,eos]-base[:,c]
                    native_cap=gain*float(torch.outer(read.double(),error.double()).norm())
                    share=p.joint_strength
                    if s['memory'] is not None:
                        partner,memory_row=s['memory'].prepare(s['keys'][slot],sign,int(s['core'].chemistry.tick),partner,share)
                        share=memory_row['auxiliary_share']
                    radius=math.sqrt(2.)*share*native_cap
                    correction,joint,joint_rows=joint_request(read.double(),partner,w_base,Q,
                        sign=sign,radius=radius,margin=p.joint_margin,rotated=p.mode in ('joint_rotated','joint_memory_rotated'))
                    aux[:,eos]+=correction;aux[:,c]-=correction
                    joint.update(actual_pre_margins=(joint_rows@before_w).tolist(),
                                 cached_partner_sha256=data_sha256(partner),live_read_sha256=data_sha256(read))
    progress=s['pace'].observe(slot) if s['pace'] is not None else None
    candidate,receipt=bounded_delta(W,s['origin'],read,error,gain,Q,aux,p,progress=progress)
    W.copy_(candidate);s['visited'].add(slot)
    if balance is not None:
        eos,c=pair_cols;after_w=W[:,eos].double()-W[:,c].double()
        h=float(pair_mid@after_w);ss=float(pair_live_diff@after_w)
        balance.update(mixed_h_after=h,mixed_s_after=ss,mixed_min_pair_margin_after=ss*.5-abs(h),
                       reference_s_after=float(pair_ref@after_w),reference_h_after=float(s['slots'][slot][2]@after_w),actual_total_delta_h=h-balance['mixed_h_before'],
                       actual_total_delta_mixed_s=ss-balance['mixed_s_before'])
    if joint is not None:
        eos,c=pair_cols;after_w=W[:,eos].double()-W[:,c].double()
        actual=joint_rows@after_w
        joint.update(actual_rounded_margins=actual.tolist(),actual_residual_deficits=(p.joint_margin-actual).clamp_min(0).tolist(),
                     actual_rounded_both_met=bool((actual>=p.joint_margin).all()))
        if memory_row is not None:
            memory_row['debt_after']=s['memory'].commit(s['keys'][slot],sign,memory_row['physical_tick'],read,joint['actual_residual_deficits'])
            joint['memory']=memory_row
    receipt.update(pair_index=slot[0],position=slot[1],target=row['target'],matched_fork=slot in s['slots'],
                   gate=gate,slope=slope,actual_pair_gap=gap,raw_logits_sha256=row['raw_logits_sha256'],shared_axis_requested_norm=axis_requested_norm,balance=balance,joint=joint)
    s['rows'].append(receipt)
    return receipt['native_requested_norm'],receipt['applied_norm']
