"""Actual nested Flat evaluation and foreign access regression (old CAM safety)."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context,Context
from unittest.mock import patch
import weakref,gc
import pytest
from nightlab_native_fixtures import owner as native_owner
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.evaluation_ownership import require_evaluation_access

PROMPT='alpha gives beta query agent'

def sha(c):return data_sha256(c.export_runtime_state())
def output(r):return data_sha256({k:v for k,v in r.items() if k!='latency_ms'})

def test_ordinary_native_nested_same_owner_and_default_generation_parity():
    c=native_owner(761)
    try:
        start=sha(c)
        with c.evaluation_context(strict_content=True):
            ordinary=output(c.pure_neural_generate_response(PROMPT,max_tokens=1))
        assert sha(c)==start
        with c.evaluation_context(strict_content=True):
            outer=sha(c)
            with c.evaluation_context(strict_content=True):
                assert c._evaluation_depth==2
                nested=output(c.pure_neural_generate_response(PROMPT,max_tokens=1))
            assert sha(c)==outer and c._evaluation_depth==1
        assert sha(c)==start and ordinary==nested
    finally:c.close()

def test_foreign_thread_and_context_fail_before_native_snapshot_or_imprint():
    c=native_owner(769)
    try:
        pin=sha(c)
        def enter():
            with c.evaluation_context(strict_content=True):pytest.fail('foreign snapshot reached')
        def generate():return c.pure_neural_generate_response(PROMPT,max_tokens=1)
        with c.evaluation_context(strict_content=True):
            inner=sha(c);copied=copy_context()
            with patch.object(c,'export_runtime_state',side_effect=AssertionError('foreign snapshot reached')),\
                 patch.object(c,'_online_dopamine_imprint_from_user',side_effect=AssertionError('foreign imprint reached')):
                with ThreadPoolExecutor(1) as pool:
                    for action in (enter,generate,lambda:copied.run(enter),lambda:copied.run(generate)):
                        with pytest.raises(RuntimeError,match='another or expired'):
                            pool.submit(action).result(timeout=10)
                with pytest.raises(RuntimeError,match='another or expired'):Context().run(enter)
            assert sha(c)==inner
        assert sha(c)==pin
        # An expired copied context may begin a new ordinary read-only
        # evaluation, but cannot access a different live transaction.
        with c.evaluation_context():
            with pytest.raises(RuntimeError,match='another or expired'):copied.run(generate)
        copied.run(lambda: _actual(c))
        assert sha(c)==pin
    finally:c.close()

def _actual(c):
    with c.evaluation_context(strict_content=True):return c.pure_neural_generate_response(PROMPT,max_tokens=1)

def test_async_foreign_task_and_shared_cortical_receiver_refused():
    c=native_owner(773);other=native_owner(787)
    try:
        original=other.moe_cortex;other.moe_cortex=c.moe_cortex
        initial=sha(c)
        async def run():
            async def foreign():return c.pure_neural_generate_response(PROMPT,max_tokens=1)
            with c.evaluation_context():
                now=sha(c)
                with pytest.raises(RuntimeError,match='another or expired'):await asyncio.create_task(foreign())
                with pytest.raises(RuntimeError,match='shared with another'):
                    with other.evaluation_context():pass
                with pytest.raises(RuntimeError,match='another or expired'):
                    other.pure_neural_generate_response(PROMPT,max_tokens=1)
                assert sha(c)==now
        try:asyncio.run(run())
        finally:other.moe_cortex=original
        assert sha(c)==initial
    finally:other.close();c.close()

def test_native_exception_revokes_and_no_stale_context_owner_retention():
    c=native_owner(797);pin=sha(c);copied=None
    try:
        original=c._language_token_distribution
        def fail(*a,**kw):
            nonlocal copied
            result=original(*a,**kw);copied=copy_context();raise RuntimeError('after actual native distribution')
        with pytest.raises(RuntimeError,match='after actual native distribution'):
            with c.evaluation_context(strict_content=True):
                with patch.object(c,'_language_token_distribution',side_effect=fail):
                    c.pure_neural_generate_response(PROMPT,max_tokens=1)
        assert copied is not None and sha(c)==pin
        require_evaluation_access(c)
        copied.run(lambda:_actual(c))
        assert sha(c)==pin
    finally:c.close()
    del fail,original
    ref=weakref.ref(c);del c;gc.collect()
    # copied ContextVar frames no longer retain the receiver; other runtime
    # references (prediction credits, backup cache) are also absent here.
    assert ref() is None


def test_foreign_flat_step_and_cam_public_entries_fail_before_native_mutation():
    from ziwago.research.cam_native_retry_controller import run_native_retry
    from ziwago.research.cam_sparse_terminal_margin import apply_sparse_terminal_margin
    from ziwago.research.cam_terminal_margin_credit import apply_terminal_margin
    c=native_owner(809);other=native_owner(811)
    try:
        start=sha(c);other_start=sha(other)
        def retry(owner):
            return run_native_retry(owner,None,None,valid_at=0,known_at=0,prompt="alpha",next_token_id=1,policy=None,anchor_sha256="",source_sha256="",disposable=True)
        def credit(owner,fn):
            return fn(owner,policy=None,X=None,Y=None,T=None,bank_sha256="",anchor_sha256="",source_sha256="",disposable=True)
        with c.evaluation_context(strict_content=True):
            current=sha(c);copied=copy_context()
            with patch.object(c.life,"tick",side_effect=AssertionError("foreign physical tick reached")),\
                 patch.object(other.life,"tick",side_effect=AssertionError("foreign physical tick reached")):
                with ThreadPoolExecutor(1) as pool:
                    for fn in (lambda:c.step(),lambda:other.step(),lambda:retry(c),lambda:retry(other),
                               lambda:credit(c,apply_sparse_terminal_margin),lambda:credit(other,apply_terminal_margin),
                               lambda:copied.run(c.step)):
                        with pytest.raises(RuntimeError,match="another or expired"):
                            pool.submit(fn).result(timeout=10)
                for fn in (lambda:other.step(),lambda:retry(other),lambda:credit(other,apply_sparse_terminal_margin)):
                    with pytest.raises(RuntimeError,match="another or expired"):fn()
            assert sha(c)==current and sha(other)==other_start
        assert sha(c)==start and sha(other)==other_start
    finally:other.close();c.close()
