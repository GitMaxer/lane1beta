"""Disposable, exact-owner training exposure/credit research scope.

The pilot is training-only. Matched arms use the pilot's immutable physical
window schedule, not their current event outcomes. The sham gates only direct
rescued SLL supervised credit with the native learn gain=0 path. Local cortical
plasticity, memory, dynamics and ordinary-event credit remain enabled. This is
not a live/staged assimilation API or a target-dependent inference controller.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
import math
import torch

_SCOPE=ContextVar('cam_yoked_training_scope',default=None)
# Explicit research-only projector gains. Every native target still receives
# positive local credit. No score, timing, memory, or inference override.
PROJECTOR_MODES=('projector_native','projector_half_eos','projector_uniform')
from .cam_paired_terminal_credit import MODES as PAIRED_PROJECTOR_MODES
from .cam_transactional_pair_credit import MODES as TRANSACTION_PROJECTOR_MODES
from .cam_pair_feedback import ALL_MODES as FEEDBACK_PROJECTOR_MODES
_TRANSACTION_MODES=TRANSACTION_PROJECTOR_MODES+FEEDBACK_PROJECTOR_MODES[1:]
_PAIR_ONLY_MODES=PAIRED_PROJECTOR_MODES+TRANSACTION_PROJECTOR_MODES+FEEDBACK_PROJECTOR_MODES
_ALL_PROJECTOR_MODES=PROJECTOR_MODES+_PAIR_ONLY_MODES



@dataclass(frozen=True)
class ExposurePlan:
    positions: tuple[int,...]
    window_ticks: tuple[tuple[int,...],...]
    training_sha256: str

    def __post_init__(self):
        if (type(self.positions) is not tuple or not self.positions or len(self.positions)>256
                or any(type(p) is not int or p<0 for p in self.positions)
                or type(self.window_ticks) is not tuple or len(self.window_ticks)!=len(self.positions)
                or any(type(w) is not tuple or not 1<=len(w)<=5 or any(type(t) is not int or not 1<=t<=128 for t in w)
                       for w in self.window_ticks)
                or not isinstance(self.training_sha256,str) or len(self.training_sha256)!=64
                or any(c not in '0123456789abcdef' for c in self.training_sha256)):
            raise ValueError('Invalid immutable training exposure plan')


def plan_from_pilot(rows, training_sha256):
    if not rows or any(r.get('learning_observed') is not True for r in rows):
        raise ValueError('Complete observed pilot required')
    return ExposurePlan(tuple(r['position'] for r in rows),tuple(tuple(r['window_ticks']) for r in rows),training_sha256)


@contextmanager
def yoked_training_trial(core,*,mode,positions,training_sha256,anchor_sha256,source_sha256,
                         plan=None,disposable=False):
    from .cam_stepwise import _identity
    from ziwago.organism.trainer_handoff import runtime_source_sha256
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    positions=tuple(positions)
    if (disposable is not True or _SCOPE.get() is not None or mode not in ('observe','active','sham','hold_eos','hold_content',*_ALL_PROJECTOR_MODES)
            or not positions or len(positions)>256 or any(type(p) is not int or p<0 for p in positions)
            or not isinstance(training_sha256,str) or len(training_sha256)!=64
            or any(c not in '0123456789abcdef' for c in training_sha256)
            or (mode=='observe' and plan is not None)
            or (mode!='observe' and (type(plan) is not ExposurePlan or plan.positions!=positions or plan.training_sha256!=training_sha256))
            or getattr(core,'_evaluation_depth',0) or not getattr(core.life.cfg,'language_full_window',False)):
        raise ValueError('Require isolated disposable training owner and declared matched plan')
    if _identity(core)!=anchor_sha256 or runtime_source_sha256()!=source_sha256:
        raise ValueError('Exact training source or starting state mismatch')
    require_quiescent_prediction_credit(core.spiking_language_loop,'yoked training')
    if mode in _ALL_PROJECTOR_MODES:
        _projector_preflight(core.spiking_language_loop)
    if mode in _PAIR_ONLY_MODES:
        W=core.spiking_language_loop.w_projector
        if W.device.type!='cpu' or W.dtype!=torch.float32 or W.numel()>1_000_000 or W.ndim!=2:
            raise ValueError('Paired projector requires bounded CPU FP32 SGD')
    state={'core':core,'mode':mode,'plan':plan,'positions':positions,'rows':[],'pending':None,'training_sha256':training_sha256,'admitted':False,'targets':None}
    token=_SCOPE.set(state)
    try:
        yield state['rows']
        require_quiescent_prediction_credit(core.spiking_language_loop,'yoked training completion')
        if (not state['admitted'] or state.get('feedback_pair') is not None or state.get('transaction') is not None or state['pending'] is not None or len(state['rows'])!=len(positions)
                or any(not r['learning_observed'] for r in state['rows'])):
            raise RuntimeError('Incomplete training exposure ledger; reject entire disposable run')
        if runtime_source_sha256()!=source_sha256:raise RuntimeError('Runtime source changed during training')
    except BaseException:
        # Entered quiescent and this explicitly disposable owner is fenced.
        # A failed training attempt may leave one unconsumed receipt; discard
        # only that attempt's receipt so its caller can restore the before-image.
        from ziwago.cortex.spiking_language import _PREDICTIONS
        _PREDICTIONS.pop(core.spiking_language_loop,None)
        raise
    finally:_SCOPE.reset(token)


def training_manifest(pairs,modules,wave_idx,query_mode):
    """Full declared supervised curriculum, scope and protocol, excluding treatment."""
    from ziwago.app.data import TokenizedDialogPair
    from ziwago.organism.trainer_handoff import data_sha256
    if (not isinstance(pairs,(tuple,list)) or not pairs or any(type(p) is not TokenizedDialogPair or p.split!='train' for p in pairs)
            or type(wave_idx) is not int or wave_idx<0 or not isinstance(query_mode,str)):
        raise ValueError('Yoked experiment requires explicit training-only pair inventory')
    return data_sha256({'pairs':[asdict(p) for p in pairs],'modules':sorted(modules),'wave_idx':wave_idx,'query_mode':query_mode})


def admit_wave(core,pairs,training_modules,wave_idx,query_mode):
    s=_SCOPE.get()
    if s is None or s['core'] is not core:return
    modules=core._normalize_training_modules(training_modules)
    if (s['admitted'] or 'spiking' not in modules or training_manifest(pairs,modules,wave_idx,query_mode)!=s['training_sha256']):
        raise ValueError('Native wave differs from declared yoked training manifest')
    positions=[];targets=[]
    for p in pairs:
        target=list(p.response_ids)+([core.eos_token_id] if p.is_final else [])
        positions.extend(range(len(target)));targets.extend(target)
    if tuple(positions)!=s['positions']:raise ValueError('Native target inventory differs from declared positions')
    if s['mode'] in _PAIR_ONLY_MODES and (
        len(pairs)>128 or any(not p.is_final or len(p.response_ids)!=1 or p.response_ids[0]==core.eos_token_id for p in pairs)):
        raise ValueError('Paired projector scope requires single-content final TRAIN pairs')
    s['admitted']=True;s['targets']=tuple(targets)


def begin_window(core,position,training_window,extra_windows):
    s=_SCOPE.get()
    if s is None or s['core'] is not core:return None
    if (not s['admitted'] or not training_window or not core.life.training_active or getattr(core,'_evaluation_depth',0)
            or s['pending'] is not None or len(s['rows'])>=len(s['positions'])
            or s['positions'][len(s['rows'])]!=position):
        raise RuntimeError('Yoked session encountered undeclared native training window')
    index=len(s['rows']); plan=s['plan']
    expected=None if plan is None else plan.window_ticks[index]
    if expected is not None and extra_windows!=0:
        raise ValueError('Fixed schedule cannot be stacked with adaptive recovery cap')
    requested=extra_windows if expected is None else len(expected)-1
    if type(requested) is not int or not 0<=requested<=4:raise ValueError('Yoked study exceeds small experimental cap')
    return dict(index=index,position=position,before=int(core.chemistry.tick),extra_windows=requested,
                fixed=expected is not None,expected=expected)


def finish_window(core,handle,out):
    if handle is None:return
    s=_SCOPE.get()
    if s is None or s['core'] is not core or s['pending'] is not None:raise RuntimeError('Lost exact training window owner')
    frames=tuple(out.zone_event_frames); ids=[f.tick_id for f in frames]
    after=int(core.chemistry.tick)
    if not ids or ids!=list(range(handle['before']+1,after+1)):
        raise ValueError('Missing chronological training physical frames')
    dwell=getattr(out,'dwell_telemetry',{}) or {}; native=dwell.get('recovery_windows')
    sizes=tuple(w['actual_ticks'] for w in native) if native else (len(frames),)
    if (not sizes or any(type(t) is not int or t<1 for t in sizes) or sum(sizes)!=len(frames)
            or len(sizes)>handle['extra_windows']+1
            or (handle['expected'] is not None and sizes!=handle['expected'])):
        raise ValueError('Unmatched actual training exposure schedule')
    from ziwago.organism.trainer_handoff import data_sha256
    fresh=[];spikes=[];source_sha=[]
    for f in frames:
        final=getattr(f,'mesh_final_source',None); source=getattr(f,'spikes_by_zone',None)
        if not isinstance(final,torch.Tensor) or not isinstance(source,torch.Tensor):raise ValueError('Actual native final-source and cortical frames required')
        activity=getattr(f,'mesh_activity',None);raw=getattr(f,'mesh_winner_zones',None)
        if not isinstance(activity,torch.Tensor) or not isinstance(raw,torch.Tensor):raise ValueError('Missing actual mesh activity or raw proposals')
        fresh.append(int(torch.count_nonzero(final>=0)));spikes.append(int(torch.count_nonzero(source)))
        source_sha.append(data_sha256([source,raw,final,activity]))
    events=[];offset=0
    for n in sizes:
        events.append(any(fresh[offset:offset+n]));offset+=n
    if native and (len(native)!=len(events) or any(w.get('final_zonal_event') is not observed for w,observed in zip(native,events,strict=True))):
        raise ValueError('Native recovery receipt disagrees with final source events')
    if handle['expected'] is None and any(events[:-1]):raise ValueError('Adaptive pilot continued after fresh event')
    row=dict(index=handle['index'],position=handle['position'],tick_before=handle['before'],tick_after=after,
             window_ticks=list(sizes),window_eventful=events,frame_tick_ids=ids,fresh_winners_by_tick=fresh,
             source_spikes_by_tick=spikes,source_frame_sha256=source_sha,first_window_eventful=events[0],any_eventful=any(events),
             direct_recovery=not events[0] and any(events[1:]),
             primary_event_with_extra=events[0] and len(events)>1,learning_observed=False)
    s['rows'].append(row);s['pending']=(out,row)


def _credit_weights(loop):
    from ziwago.organism.trainer_handoff import data_sha256
    return data_sha256([loop.w_projector,loop.mesh_vector_encoder,loop.temporal_encoder])


def credit_control(core,out,task_gain,target):
    s=_SCOPE.get()
    if s is None or s['core'] is not core:return None
    if s['pending'] is None or s['pending'][0] is not out:raise RuntimeError('Yoked credit has no matching physical receipt')
    row=s['pending'][1]
    if type(target) is not int or target!=s['targets'][row['index']]:raise ValueError('Training target differs from manifest')
    row['target_token_id']=target
    if not math.isfinite(float(task_gain)) or task_gain<=0:raise ValueError('Unexpected blocked native learning gate')
    if bool(core.spiking_language_loop.last_spike_nonzero) is not row['any_eventful']:
        raise ValueError('Native decoder event flag differs from actual training window')
    held=row['direct_recovery'] and (s['mode']=='sham' or (s['mode']=='hold_eos' and target==core.eos_token_id)
                                    or (s['mode']=='hold_content' and target!=core.eos_token_id))
    row.update(target_is_eos=target==core.eos_token_id,requested_credit_gain=float(task_gain),effective_credit_gain=0.0 if held else float(task_gain),
               recovery_credit_held=held,total_updates_before=int(core.spiking_language_loop.total_updates))
    if s['mode'] in FEEDBACK_PROJECTOR_MODES:
        from .cam_pair_feedback import begin
        begin(s,core.spiking_language_loop,row)
    return (row,_credit_weights(core.spiking_language_loop) if held else None)


def finish_credit(core,control,update):
    if control is None:return
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    s=_SCOPE.get();row,before=control;loop=core.spiking_language_loop
    if s is None or s['core'] is not core or s['pending'] is None or s['pending'][1] is not row:
        raise RuntimeError('Lost exact credit scope')
    require_quiescent_prediction_credit(loop,'yoked token credit')
    delta=int(loop.total_updates)-row['total_updates_before'];updated=update.get('updated')
    if type(updated) is not bool or delta!=int(updated):raise ValueError('Native learning update accounting mismatch')
    if row['recovery_credit_held']:
        if updated or update.get('loss') is not None or _credit_weights(loop)!=before:
            raise ValueError('Held recovery credit nevertheless changed decoder learning')
        update['skip_reason']='cam_yoked_direct_recovery_credit_held'
    if s['mode'] in _ALL_PROJECTOR_MODES:
        if bool(row.get('projector_credit')) is not updated:
            raise ValueError('Scoped projector ledger differs from native learning')
    if s['mode'] in _TRANSACTION_MODES:
        from .cam_transactional_pair_credit import finish_event
        finish_event(s,loop,row,update)
    if s['mode'] in FEEDBACK_PROJECTOR_MODES:
        from .cam_pair_feedback import finish
        finish(s,row,updated)
    row.update(learning_observed=True,updated=updated,loss=update.get('loss'),skip_reason=update.get('skip_reason'),
               update_count_delta=delta,held_weights_verified=bool(row['recovery_credit_held']))
    s['pending']=None


def _projector_preflight(loop):
    from . import (cam_fork_credit, cam_axis_credit, cam_mistake_projector,
                   cam_meta_projector, cam_margin_step, cam_historic_margin,
                   cam_rms_margin, cam_blind_gain)
    if (getattr(loop,'projector_optimizer','sgd')!='sgd'
            or getattr(loop,'projector_weight_decay',0.)!=0.
            or not getattr(loop,'projector_updates_enabled',True)
            or any(m._SCOPE.get() is not None for m in (
                cam_fork_credit,cam_axis_credit,cam_mistake_projector,cam_meta_projector,
                cam_margin_step,cam_historic_margin,cam_rms_margin,cam_blind_gain))):
        raise ValueError('Position gain requires unstacked native SGD without decay')


def projector_update_if_scoped(loop,read,error,out,target,gain):
    """Use the native rank-one update at the actual eventful learning boundary.

    Position/target comes only from the admitted TRAIN manifest. The yoke
    already verifies exact cortical receipt and clock; forbid other credit
    operators and apply gain after the local transpose credit has been formed.
    """
    s=_SCOPE.get()
    if s is None or s['mode'] not in _ALL_PROJECTOR_MODES or s['core'].spiking_language_loop is not loop:
        return None
    from ziwago.organism.trainer_handoff import data_sha256
    from ziwago.cortex.spiking_language import _update_projector
    _projector_preflight(loop)
    if (not s['core'].life.training_active or getattr(s['core'],'_evaluation_depth',0)
            or s['pending'] is None or s['pending'][0] is not out or not math.isfinite(gain) or gain<=0):
        raise RuntimeError('No exact eventful native training credit owner')
    row=s['pending'][1]
    if ('projector_credit' in row or not row['any_eventful'] or row['target_token_id']!=target
            or row['recovery_credit_held']):
        raise RuntimeError('Unexpected or reused native position credit')
    factor=(.5 if row['target_is_eos'] else 1.) if s['mode']=='projector_half_eos' else (.75 if s['mode']=='projector_uniform' else 1.)
    W=loop.w_projector
    x,e=read.detach().to(W),error.detach().to(W)
    if s['mode'] in _TRANSACTION_MODES:
        from .cam_transactional_pair_credit import stage_event
        return stage_event(s,loop,row,x,e,gain)
    if s['mode'] in PAIRED_PROJECTOR_MODES:
        from .cam_paired_terminal_credit import scoped_step
        return scoped_step(s,loop,row,x,e,gain)
    before=data_sha256(W)
    result=_update_projector(W,x,e,gain*factor,optimizer='sgd',weight_decay=0.)
    row['projector_credit']=dict(factor=factor,requested_gain=gain,applied_gain=gain*factor,
        feature=x.detach().cpu().tolist(),error=e.detach().cpu().tolist(),
        before_sha256=before,after_sha256=data_sha256(W),requested_update_norm=result[0],applied_delta_norm=result[1])
    return result

def local_feedback_if_scoped(loop,error,out,target):
    """Select training-only transpose transport, never forward logits/error."""
    s=_SCOPE.get()
    if s is None or s["mode"] not in FEEDBACK_PROJECTOR_MODES or s["core"].spiking_language_loop is not loop:
        return None
    _projector_preflight(loop)
    if (not s["core"].life.training_active or getattr(s["core"],"_evaluation_depth",0)
            or s["pending"] is None or s["pending"][0] is not out):
        raise RuntimeError("No exact local feedback receipt owner")
    row=s["pending"][1]
    if not row["any_eventful"] or row["target_token_id"]!=target or row["recovery_credit_held"]:
        raise RuntimeError("Unexpected local feedback event")
    from .cam_pair_feedback import feedback
    return feedback(s,loop,row,error)
