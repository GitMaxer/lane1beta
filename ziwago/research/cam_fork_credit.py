"""Training-only contextual fork contrastive credit inside native SLL.

One exact physical, single-use forward supplies raw logits. Add a bounded
zero-sum local error on the two competing columns **only** at predeclared
supervised same-prefix opposite-EOS forks. No inference path is changed.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F

_SCOPE=ContextVar('cam_fork_credit_scope',default=None)


@dataclass(frozen=True)
class ForkCreditPolicy:
    gain:float=0.0
    margin:float=.15
    temperature:float=.5
    include_all_legal:bool=False
    def __post_init__(self):
        if (any(type(x) not in (int,float) or not math.isfinite(x) for x in (self.gain,self.margin,self.temperature))
                or not 0<=self.gain<=1 or not 0<=self.margin<=2 or not .1<=self.temperature<=2 or type(self.include_all_legal) is not bool):raise ValueError('Bounded local training-only contrast required')


def local_fork_error(logits,error,target_col,eos_col,policy):
    """Negative gradient of gain*T*softplus((margin-gap)/T) plus native CE.

    STOP compares EOS against strongest actual non-EOS. CONTINUE compares
    the legal supervised content target against EOS. The extra direction has
    exactly two columns; the original CE term remains intact.
    """
    if (type(policy) is not ForkCreditPolicy or not isinstance(logits,torch.Tensor) or logits.ndim!=1 or logits.numel()<2
            or not isinstance(error,torch.Tensor) or error.shape!=logits.shape or error.device!=logits.device or error.dtype!=logits.dtype
            or not logits.is_floating_point() or not bool(torch.isfinite(logits).all() and torch.isfinite(error).all())
            or type(target_col) is not int or type(eos_col) is not int or not 0<=target_col<len(logits) or not 0<=eos_col<len(logits)):
        raise ValueError('Invalid native full-vocabulary contrast geometry')
    if target_col==eos_col:
        competitor=int(logits.masked_fill(torch.arange(len(logits),device=logits.device)==eos_col,-torch.inf).argmax());desired=eos_col
    else:desired=target_col;competitor=eos_col
    # FP64 only for the detached scalar receipt and bounded step; the native
    # error vector stays in its original dtype/device.
    gap=logits[desired].double()-logits[competitor].double();arg=(policy.margin-gap)/policy.temperature
    slope=policy.gain*torch.sigmoid(arg);loss=policy.gain*policy.temperature*F.softplus(arg)
    if not bool(torch.isfinite(gap) and torch.isfinite(slope) and torch.isfinite(loss)):raise ValueError('Nonfinite contrastive local credit')
    r=dict(desired_col=desired,competitor_col=competitor,supervised_gap=float(gap),aux_loss=float(loss),aux_slope=float(slope),aux_direction_l2=math.sqrt(2)*float(slope),
           kind='stop' if target_col==eos_col else 'continue',applied=bool(policy.gain and float(slope)>0))
    if policy.gain==0:return error,r
    result=error.clone();result[desired]+=slope.to(error);result[competitor]-=slope.to(error)
    if not bool(torch.isfinite(result).all()):raise ValueError('Nonfinite native contrastive error')
    return result,r


@contextmanager
def fork_training_trial(core,*,policy,train_pairs,fork_indices,training_sha256,anchor_sha256,source_sha256,disposable=False):
    from .cam_stepwise import _identity
    from ziwago.organism.trainer_handoff import runtime_source_sha256,data_sha256
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    # Validate *actual* training pairs again at native wave admission. These
    # indices are data-only and identify the declared opposite-EOS positions.
    if (disposable is not True or type(policy) is not ForkCreditPolicy or _SCOPE.get() is not None
            or getattr(core,'_evaluation_depth',0) or not isinstance(train_pairs,(tuple,list)) or not train_pairs
            or not isinstance(training_sha256,str) or len(training_sha256)!=64 or not fork_indices):raise ValueError('Explicit exact disposable supervised fork scope required')
    if _identity(core)!=anchor_sha256 or runtime_source_sha256()!=source_sha256:raise ValueError('Exact fork training anchor/source mismatch')
    require_quiescent_prediction_credit(core.spiking_language_loop,'fork training')
    plan={};seen=set();eos=core.eos_token_id
    for a,b in fork_indices:
        if (type(a) is not int or type(b) is not int or a==b or a in seen or b in seen or not 0<=a<len(train_pairs) or not 0<=b<len(train_pairs)):
            raise ValueError('Invalid unique training fork pair indices')
        p,q=train_pairs[a],train_pairs[b];short=tuple(p.response_ids);long=tuple(q.response_ids)
        if (p.split!='train' or q.split!='train' or not p.is_final or not q.is_final or not short or len(long)<=len(short)
                or long[:len(short)]!=short or eos in long or len(p.stimulus_ids)!=len(q.stimulus_ids) or p.stimulus_ids==q.stimulus_ids):
            raise ValueError('Training fork indices must bind strict shared prefix and opposite decisions')
        seen.update((a,b));pos=len(short)
        plan[(a,pos)]=(short,eos,'stop',True);plan[(b,pos)]=(short,long[pos],'continue',True)
        if policy.include_all_legal:
            # Independently declared complete target sequence, including the
            # common onset and final legal stop. No rollout-derived labels.
            for i,answer in ((a,short),(b,long)):
                for j,target in enumerate((*answer,eos)):
                    if (i,j) not in plan:
                        plan[(i,j)]=(answer[:j],target,'stop' if target==eos else 'continue',False)
    s={'core':core,'loop':core.spiking_language_loop,'policy':policy,'plan':plan,'manifest':training_sha256,
       'rows':[],'visited':set(),'pending':None,'admitted':False,'declared_pairs':data_sha256([p.__dict__ for p in train_pairs])}
    token=_SCOPE.set(s)
    try:
        yield s['rows']
        require_quiescent_prediction_credit(s['loop'],'fork training completion')
        if (not s['admitted'] or s['pending'] is not None or s['visited']!=set(plan) or runtime_source_sha256()!=source_sha256):
            raise RuntimeError('Incomplete exact supervised fork credit receipt')
    except BaseException:
        from ziwago.cortex.spiking_language import _PREDICTIONS
        _PREDICTIONS.pop(s['loop'],None)
        raise
    finally:_SCOPE.reset(token)


def admit_fork_wave(core,pairs,modules,wave_idx,query_mode):
    s=_SCOPE.get()
    if s is None or s['core'] is not core:return
    from .cam_yoked_training import training_manifest
    from ziwago.organism.trainer_handoff import data_sha256
    normalized=core._normalize_training_modules(modules)
    if (s['admitted'] or 'spiking' not in normalized or training_manifest(pairs,normalized,wave_idx,query_mode)!=s['manifest']
            or data_sha256([p.__dict__ for p in pairs])!=s['declared_pairs']):raise ValueError('Fork training manifest mismatch')
    s['admitted']=True


def begin_fork_credit(core,pair_index,pos,prefix,target,out):
    s=_SCOPE.get()
    if s is None or s['core'] is not core:return None
    if not s['admitted'] or s['pending'] is not None or getattr(core,'_evaluation_depth',0) or not core.life.training_active:
        raise RuntimeError('Fork scope outside admitted native teaching')
    slot=(pair_index,pos)
    if slot not in s['plan']:return None
    expected,expected_target,kind,matched_fork=s['plan'][slot]
    if slot in s['visited'] or tuple(prefix)!=expected or target!=expected_target:raise ValueError('Native fork target/prefix differs from manifest')
    frames=tuple(out.zone_event_frames);ticks=[f.tick_id for f in frames]
    if not ticks or ticks!=list(range(ticks[0],int(core.chemistry.tick)+1)):raise ValueError('Fork credit lacks actual chronological physical receipt')
    row=dict(pair_index=pair_index,position=pos,prefix=list(prefix),target=target,kind=kind,matched_fork=matched_fork,physical_tick_ids=ticks,
             native_event=bool(s['loop'].last_spike_nonzero),error_observed=False)
    s['pending']=(out,row);s['visited'].add(slot)
    return row


def fork_error_if_scoped(loop,logits,error,target_col,cortical_out):
    s=_SCOPE.get()
    if s is None or s['loop'] is not loop or s['pending'] is None:return None
    out,row=s['pending']
    if out is not cortical_out or row['error_observed'] or not row['native_event'] or loop.token_ids[target_col]!=row['target']:
        raise ValueError('Local fork credit does not match latest owned forward')
    if logits.shape!=(len(loop.token_ids),) or s['core'].eos_token_id not in loop.token_to_col:
        raise ValueError('Require actual complete registered vocabulary')
    adjusted,receipt=local_fork_error(logits,error,target_col,loop.token_to_col[s['core'].eos_token_id],s['policy'])
    row.update(receipt,error_observed=True,raw_logits_sha256=None)
    from ziwago.organism.trainer_handoff import data_sha256
    row['raw_logits_sha256']=data_sha256(logits)
    row['native_ce_error_l2']=float(error.detach().double().norm());row['combined_error_l2']=float(adjusted.detach().double().norm())
    return adjusted if s['policy'].gain else None


def finish_fork_credit(core,row,update):
    if row is None:return
    s=_SCOPE.get()
    if s is None or s['core'] is not core or s['pending'] is None or s['pending'][1] is not row:
        raise RuntimeError('Lost exact fork credit owner')
    updated=update.get('updated')
    if type(updated) is not bool or updated!=row['error_observed'] or (updated and not row['native_event']):
        raise ValueError('Fork credit does not match actual native update')
    row.update(updated=updated,skip_reason=update.get('skip_reason'),native_ce_loss=update.get('loss'))
    s['rows'].append(row);s['pending']=None
