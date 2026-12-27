"""Exact disposable training-only counterpart of read-only context transport.

Only the observed prompt vector and actual retrieved pole enter the tangent
transform. This scope never alters labels, token scores, clocks or inference.
"""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
import torch
from .cam_context_transport import ContextTransport,tangent_transport

_SCOPE=ContextVar('cam_training_transport_scope',default=None)


@contextmanager
def training_transport_trial(core,*,policy,train_pairs,training_sha256,anchor_sha256,source_sha256,disposable=False,query_mode='native'):
    from .cam_stepwise import _identity
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    from ziwago.app.data import TokenizedDialogPair
    if (type(policy) is not ContextTransport or policy.mode not in ('native','residual','angle_control')
        or query_mode not in ('native','consistent','angle_control') or (query_mode!='native' and policy.mode!='native')
        or disposable is not True or _SCOPE.get() is not None or getattr(core,'_evaluation_depth',0)
        or core.life.training_active or not isinstance(train_pairs,(list,tuple)) or not 1<=len(train_pairs)<=128
        or any(type(p) is not TokenizedDialogPair or p.split!='train' or not p.is_final for p in train_pairs)
        or not isinstance(training_sha256,str) or len(training_sha256)!=64):
        raise ValueError('Require bounded exact disposable training transport')
    if _identity(core)!=anchor_sha256 or runtime_source_sha256()!=source_sha256:
        raise ValueError('Exact training context source/owner mismatch')
    require_quiescent_prediction_credit(core.spiking_language_loop,'training context transport')
    s=dict(core=core,policy=policy,query_mode=query_mode,manifest=training_sha256,prompt_ids=tuple(tuple(p.stimulus_ids) for p in train_pairs),
           pair_digest=data_sha256([p.__dict__ for p in train_pairs]),admitted=False,pending=None,rows=[])
    token=_SCOPE.set(s)
    try:
        yield s['rows']
        require_quiescent_prediction_credit(core.spiking_language_loop,'training context completion')
        if not s['admitted'] or s['pending'] is not None or len(s['rows'])!=len(s['prompt_ids']) or runtime_source_sha256()!=source_sha256:
            raise RuntimeError('Incomplete training transport ledger')
    except BaseException:
        from ziwago.cortex.spiking_language import _PREDICTIONS
        _PREDICTIONS.pop(core.spiking_language_loop,None)
        raise
    finally:_SCOPE.reset(token)


def _own(core):
    s=_SCOPE.get()
    return s if s is not None and s['core'] is core else None


def admit_transport_wave(core,pairs,modules,wave_idx,query_mode):
    s=_own(core)
    if s is None:return
    from .cam_yoked_training import training_manifest
    from ziwago.organism.trainer_handoff import data_sha256
    modules=core._normalize_training_modules(modules)
    if (s['admitted'] or query_mode!=s['query_mode'] or 'spiking' not in modules or getattr(core,'_evaluation_depth',0)
        or training_manifest(pairs,modules,wave_idx,query_mode)!=s['manifest']
        or data_sha256([p.__dict__ for p in pairs])!=s['pair_digest']):
        raise ValueError('Training transport manifest mismatch')
    s['admitted']=True


def begin_training_query(core,pair_index,prompt_ids,raw):
    s=_own(core)
    if s is None:return
    from ziwago.organism.trainer_handoff import data_sha256
    if (not s['admitted'] or s['pending'] is not None or getattr(core,'_evaluation_depth',0) or not core.life.training_active
        or pair_index!=len(s['rows']) or pair_index>=len(s['prompt_ids']) or tuple(prompt_ids)!=s['prompt_ids'][pair_index]
        or not isinstance(raw,torch.Tensor) or raw.ndim!=1 or not bool(torch.isfinite(raw).all())):
        raise RuntimeError('Undeclared actual training prompt')
    s['pending']=dict(pair_index=pair_index,prompt_ids=list(prompt_ids),raw_sha256=data_sha256(raw),tick_before=int(core.chemistry.tick))


def transport_training_poles(core,raw,poles,mode,use_ngrams):
    s=_own(core)
    if s is None:return poles
    from ziwago.organism.trainer_handoff import data_sha256
    row=s['pending']
    if (not s['admitted'] or row is None or 'transmitted_sha256' in row or not core.life.training_active
        or getattr(core,'_evaluation_depth',0) or mode!=s['query_mode'] or use_ngrams or len(poles)!=1
        or data_sha256(raw)!=row['raw_sha256']):
        raise RuntimeError('Training transport requires one actual native prompt pole in declared training')
    policy=s['policy'];native=poles[0];transmitted=tangent_transport(native,raw.to(native),policy)
    row.update(native_sha256=data_sha256(native),transmitted_sha256=data_sha256(transmitted),
               changed=not torch.equal(native,transmitted),native_norm=float(native.double().norm()),
               transmitted_norm=float(transmitted.double().norm()),raw_norm=float(raw.double().norm()),
               delta_l2=float((transmitted-native).double().norm()))
    return poles if policy.mode=='native' else [transmitted]


def record_training_preparation(core,prep,chosen):
    """Observe the actual input of the native prep call and decoder query.

    Non-native ordered modes use the existing core implementation; the
    experimental training tangent scope is required to remain native/no-op.
    """
    s=_own(core)
    if s is None:return
    from ziwago.organism.trainer_handoff import data_sha256
    row=s['pending']
    if (row is None or 'transmitted_sha256' not in row or 'prep_sha256' in row
        or not core.life.training_active or getattr(core,'_evaluation_depth',0)
        or not all(isinstance(v,torch.Tensor) and v.ndim==1 and bool(torch.isfinite(v).all()) for v in (prep,chosen))
        or prep.shape!=chosen.shape):
        raise RuntimeError('Missing actual declared training preparation')
    ph,ch=data_sha256(prep),data_sha256(chosen)
    if (s['query_mode']=='native' and (ch!=row['transmitted_sha256'] or ph!=ch)
        or s['query_mode']=='consistent' and ph!=ch):
        raise RuntimeError('Preparation mode does not match chosen query')
    row.update(query_mode=s['query_mode'],prep_sha256=ph,chosen_sha256=ch,
               prep_chosen_l2=float((prep-chosen).double().norm()),prep_tick_before=int(core.chemistry.tick))


def finish_training_query(core,actual):
    s=_own(core)
    if s is None:return
    from ziwago.organism.trainer_handoff import data_sha256
    row=s['pending']
    if (row is None or 'chosen_sha256' not in row or data_sha256(actual)!=row['chosen_sha256']
        or not core.life.training_active or getattr(core,'_evaluation_depth',0)):
        raise RuntimeError('Prepared and actual supervised decoder query diverged')
    row.update(actual_query_sha256=data_sha256(actual),tick_after=int(core.chemistry.tick))
    if row['tick_after']<=row['prep_tick_before'] or row['prep_tick_before']<row['tick_before']:raise RuntimeError('No real physical training preparation')
    s['rows'].append(row);s['pending']=None
