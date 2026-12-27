"""Actual native transaction and copied-context CAM admission regressions."""
import asyncio
import gc
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextvars import Context, copy_context
from types import SimpleNamespace

import pytest
import torch

from test_trace_first_trainer import tiny
from test_nightlab_07_generation_receipts import CASE, configure, sha
from ziwago.evaluation.native_generation_probe import GenerationCase, run_native_generation_probe
from ziwago.research import cam_context_transport as context
from ziwago.research.cam_context_transport import CaptureLimits, ContextTransport, context_transport_trial
from ziwago.research.cam_policy import CAMPolicy, _evaluation_trial, current_ca3_steps, current_cue_policy


def _cue(core):
    x=torch.ones(core.life.hippo.episodic.cfg.n_ca3);x[::2]=-1
    return x


def _native_ca3(core):
    hip=core.life.hippo.episodic
    hip.ca3_retrieve(_cue(core))
    return dict(hip.ca3_metrics())


def _ordinary_ca3(core):
    with core.evaluation_context(strict_content=True):
        return _native_ca3(core)


def _probe(core, cases=(CASE,)):
    return run_native_generation_probe(core,cases,max_tokens=1,detailed_delivery=True)


def test_revoked_scope_cannot_resurrect_through_actual_native_evaluation(tiny):
    before=sha(tiny);ordinary=_ordinary_ca3(tiny);hip=tiny.life.hippo.episodic
    with _evaluation_trial(tiny,CAMPolicy(ca3_read_iteration=1,readout_gain=.5)) as receipt:
        saved_parent=copy_context()
        with tiny.evaluation_context(strict_content=True):
            saved_inner=copy_context()
            assert _native_ca3(tiny)['n_steps']==1
            assert current_cue_policy(tiny,cortical_learning=False,include_auxiliary_heads=False).readout_gain==.5
        with pytest.raises(RuntimeError,match='retired transaction context'):
            saved_inner.run(_ordinary_ca3,tiny)
        with tiny.evaluation_context(strict_content=True):
            assert _native_ca3(tiny)['n_steps']==1  # valid top-level lease, next actual transaction
            # This context still holds the first transaction, not the current one.
            with pytest.raises(RuntimeError,match='actual native read-only'):
                saved_inner.run(current_ca3_steps,hip,7)
        assert receipt['ca3_shortened_calls']==2
    previous=dict(receipt)
    assert saved_parent.run(_ordinary_ca3,tiny)==ordinary
    assert saved_inner.run(_ordinary_ca3,tiny)==ordinary
    # Calling the actual native method under an unrelated owner evaluation in
    # a closed copied policy is inert too, not a stale report mutation.
    with tiny.evaluation_context(strict_content=True):
        assert saved_inner.run(_native_ca3,tiny)==ordinary
        assert saved_parent.run(current_cue_policy,tiny,cortical_learning=False,include_auxiliary_heads=False) is None
    assert receipt==previous and sha(tiny)==before


def test_nested_scope_binds_actual_ancestor_and_exception_revokes(tiny):
    before=sha(tiny);ordinary=_ordinary_ca3(tiny);saved=None
    with pytest.raises(RuntimeError,match='intentional diagnostic error'):
        with tiny.evaluation_context(strict_content=True):
            with _evaluation_trial(tiny,CAMPolicy(ca3_read_iteration=1),_nested=True) as receipt:
                saved=copy_context()
                with tiny.evaluation_context(strict_content=True):
                    assert _native_ca3(tiny)['n_steps']==1  # legitimate descendant
                assert _native_ca3(tiny)['n_steps']==1
                raise RuntimeError('intentional diagnostic error')
    assert saved.run(_ordinary_ca3,tiny)==ordinary
    assert receipt['ca3_shortened_calls']==2 and sha(tiny)==before


def test_manual_nested_lease_cannot_outlive_enclosing_transaction(tiny):
    before=sha(tiny);outer=tiny.evaluation_context(strict_content=True);outer.__enter__()
    trial=_evaluation_trial(tiny,CAMPolicy(ca3_read_iteration=1),_nested=True)
    receipt=trial.__enter__()
    try:
        assert _native_ca3(tiny)['n_steps']==1
        outer.__exit__(None,None,None)
        assert sha(tiny)==before
        with tiny.evaluation_context(strict_content=True):
            with pytest.raises(RuntimeError,match='escaped its enclosing transaction'):
                _native_ca3(tiny)
    finally:
        trial.__exit__(None,None,None)
    assert sha(tiny)==before and receipt['ca3_calls']==1


def test_depth_spoof_is_not_native_read_only_admission():
    owner=object()
    core=SimpleNamespace(_evaluation_depth=0,learning_enabled=False,
                         life=SimpleNamespace(hippo=SimpleNamespace(episodic=owner)))
    with _evaluation_trial(core,CAMPolicy(ca3_read_iteration=1)):
        core._evaluation_depth=1
        with pytest.raises(RuntimeError,match='actual native read-only'):
            current_ca3_steps(owner,7)
    with pytest.raises(ValueError,match='actual native read-only'):
        with _evaluation_trial(core,CAMPolicy(ca3_read_iteration=1),_nested=True):pass


def test_foreign_thread_cannot_enter_or_use_owner_lease(tiny):
    before=sha(tiny)
    def enter():
        with tiny.evaluation_context(strict_content=True):
            pytest.fail('foreign execution entered a protected owner transaction')
    with _evaluation_trial(tiny,CAMPolicy(ca3_read_iteration=1)) as receipt:
        copied=copy_context()
        # Even before any evaluation starts, a copied parent scope is not a
        # license to enter the same owner from another worker.
        with ThreadPoolExecutor(max_workers=1) as pool:
            f=pool.submit(copied.run,enter)
            with pytest.raises(RuntimeError,match='another thread/task'):f.result()
            # Independent empty Context cannot evade the owner registry either.
            f=pool.submit(Context().run,enter)
            with pytest.raises(RuntimeError,match='another thread/task'):f.result()
            with tiny.evaluation_context(strict_content=True):
                copied_active=copy_context()
                f=pool.submit(copied_active.run,current_ca3_steps,tiny.life.hippo.episodic,7)
                with pytest.raises(RuntimeError,match='another thread/task'):f.result()
                assert _native_ca3(tiny)['n_steps']==1
    assert receipt['ca3_calls']==1 and sha(tiny)==before


def test_foreign_async_task_cannot_enter_or_use_owner_lease(tiny):
    before=sha(tiny)
    async def enter():
        with tiny.evaluation_context(strict_content=True):
            pytest.fail('child task entered protected native owner')
    async def observe():
        current_ca3_steps(tiny.life.hippo.episodic,7)
    async def run():
        with _evaluation_trial(tiny,CAMPolicy(ca3_read_iteration=1)) as receipt:
            with pytest.raises(RuntimeError,match='another thread/task'):
                await asyncio.create_task(enter())
            with tiny.evaluation_context(strict_content=True):
                with pytest.raises(RuntimeError,match='another thread/task'):
                    await asyncio.create_task(observe())
                assert _native_ca3(tiny)['n_steps']==1
            return dict(receipt)
    receipt=asyncio.run(run())
    assert receipt['ca3_calls']==1 and sha(tiny)==before


def test_actual_scope_lifetime_revokes_context_transport_and_allows_next_trial(tiny):
    core=configure(tiny,True);before=sha(core)
    ordinary=_probe(core)['rows']
    with context_transport_trial(core,ContextTransport('residual',1.)) as trace:
        copied=copy_context()
        # Same top-level scope spans two independent real free cases.
        cases=(CASE,GenerationCase('c2','f2','Where brain',('brain',)))
        result=_probe(core,cases)
        assert result['case_count']==2 and [r['query_index'] for r in trace['rows']]==[0,1]
    measured=dict(trace['capture_usage']);nrows=len(trace['rows'])
    assert copied.run(_probe,core)['rows']==ordinary
    assert len(trace['rows'])==nrows and trace['capture_usage']==measured
    # A stale context also must not prevent an explicitly opened new trial.
    def fresh():
        with context_transport_trial(core,ContextTransport()) as rows:
            out=_probe(core)
        return out,rows
    out,new_trace=copied.run(fresh)
    assert out['rows']==ordinary and len(new_trace['rows'])==1 and new_trace is not trace
    assert sha(core)==before


def test_query_allocation_rejected_before_copy_and_native_rolls_back(tiny,monkeypatch):
    core=configure(tiny,True);before=sha(core);copied=[]
    def forbidden(*args,**kwargs):
        copied.append(True)
        pytest.fail('capture allocated before admission')
    with monkeypatch.context() as m:
        m.setattr(context,'_copy',forbidden)
        with pytest.raises(RuntimeError,match='capture budget exceeded before allocation'):
            with context_transport_trial(core,ContextTransport(),limits=CaptureLimits(retained_bytes=1)) as trace:
                _probe(core)
    assert copied==[] and trace['capture_usage']['retained_tensor_bytes']==0 and sha(core)==before
    assert _probe(core)['observed_rollout_receipts_verified']


def _payload(value):
    if isinstance(value,torch.Tensor):return value.numel(),value.numel()*value.element_size()
    if isinstance(value,dict):values=value.values()
    elif isinstance(value,(list,tuple)):values=value
    else:return 0,0
    sizes=[_payload(v) for v in values]
    return sum(a for a,b in sizes),sum(b for a,b in sizes)


def test_frame_preflight_and_detached_payload_match_actual_native(tiny,monkeypatch):
    core=configure(tiny,True);before=sha(core);stacks=[];original=context._stack_cpu
    def parity(values,*,mask=False):
        actual=original(values,mask=mask)
        expected=torch.stack([(v>=0).detach().float() if mask else v.detach().float() for v in values]).cpu()
        assert torch.equal(actual,expected)
        stacks.append(actual.shape)
        return actual
    with monkeypatch.context() as m:
        m.setattr(context,'_stack_cpu',parity)
        with context_transport_trial(core,ContextTransport()) as trace:
            out=_probe(core)
    assert out['observed_rollout_receipts_verified'] and len(stacks)>=3
    cells,size=_payload([trace['rows'],trace['queries'],trace['ca3_calls']])
    measured=trace['capture_usage']
    assert measured['retained_tensor_cells']==cells and measured['retained_tensor_bytes']==size
    assert sha(core)==before
    # One byte below this exact captured payload rejects before allocating ANY
    # frame destination, while smaller earlier real captures remain valid.
    calls=[]
    def forbidden(*args,**kwargs):
        calls.append(True)
        pytest.fail('oversize frame stack allocated before admission')
    with monkeypatch.context() as m:
        m.setattr(context,'_stack_cpu',forbidden)
        with pytest.raises(RuntimeError,match='capture budget exceeded before allocation'):
            with context_transport_trial(core,ContextTransport(),limits=CaptureLimits(retained_bytes=size-1)) as failed:
                _probe(core)
    assert calls==[] and failed['capture_usage']['retained_tensor_bytes']<size and sha(core)==before
    assert _probe(core)['rows']==out['rows']


@pytest.mark.parametrize('limits', [CaptureLimits(ca3_calls=1),CaptureLimits(ca3_calls_per_query=1)])
def test_ca3_budget_applies_even_inside_real_query(tiny,limits,monkeypatch):
    core=configure(tiny,False);before=sha(core);q=torch.ones(64)
    from ziwago.cognition.language.parts.readout_math import ReadoutMath
    original=ReadoutMath.clean_up_stimulus_in_ca3_attractor
    calls=[]
    def count(*args,**kwargs):
        calls.append(True)
        return original(*args,**kwargs)
    monkeypatch.setattr(ReadoutMath,'clean_up_stimulus_in_ca3_attractor',staticmethod(count))
    with pytest.raises(RuntimeError,match='capture budget exceeded before allocation'):
        with core.evaluation_context(strict_content=True),context_transport_trial(core,ContextTransport(),limits=limits) as trace:
            context.begin_query(core,q,'native')
            core.dendritic_plateau_readout.clean_up_stimulus_in_ca3_attractor(q)
            core.dendritic_plateau_readout.clean_up_stimulus_in_ca3_attractor(q)
    assert len(trace['queries'][0]['ca3_calls'])==1 and trace['capture_usage']['ca3_calls']==1
    assert calls==[True]  # second retrieval rejected before native CA3 computation
    assert sha(core)==before


def test_global_ca3_budget_spans_sequential_transactions(tiny):
    core=configure(tiny,False);before=sha(core);q=torch.ones(64)
    with pytest.raises(RuntimeError,match='capture budget exceeded before allocation'):
        with context_transport_trial(core,ContextTransport(),limits=CaptureLimits(ca3_calls=1)) as trace:
            with core.evaluation_context(strict_content=True):
                core.dendritic_plateau_readout.clean_up_stimulus_in_ca3_attractor(q)
            with core.evaluation_context(strict_content=True):
                core.dendritic_plateau_readout.clean_up_stimulus_in_ca3_attractor(q)
    assert len(trace['ca3_calls'])==1 and trace['capture_usage']['ca3_calls']==1 and sha(core)==before


@pytest.mark.parametrize('bad',[dict(retained_bytes=True),dict(retained_cells=0),
                                 dict(ca3_calls=4097),dict(temporary_bytes=2**31)])
def test_capture_limit_invalid_values(bad):
    with pytest.raises(ValueError):CaptureLimits(**bad)


def test_closed_context_copy_does_not_pin_captured_tensor_payload(tiny):
    core=configure(tiny,True);before=sha(core)
    with context_transport_trial(core,ContextTransport()) as trace:
        saved=copy_context()
        result=_probe(core)
        ref=weakref.ref(trace['rows'][0]['vectors']['logits'])
        assert ref() is not None
    assert result['observed_rollout_receipts_verified']
    del trace
    gc.collect()
    assert ref() is None  # stale context retains no capture-state dictionary
    assert saved.run(_probe,core)['rows']==result['rows'] and sha(core)==before
