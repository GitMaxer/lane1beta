"""Actual two-native-Flat process RNG admission and ordinary parity gates."""
import asyncio,random
from contextvars import Context,copy_context
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import numpy as np
import torch
import pytest
from nightlab_native_fixtures import owner as native_owner
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.evaluation_ownership import require_evaluation_access

PROMPT='alpha gives beta query agent'

def sha(c):return data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}))
def out_sha(r):return data_sha256({k:v for k,v in r.items() if k!='latency_ms'})
def rng():
    n=np.random.get_state()
    return (data_sha256(random.getstate()),data_sha256(torch.get_rng_state()),data_sha256((n[0],torch.from_numpy(n[1].astype(np.int64)),n[2],n[3],n[4])))
def draw():random.random();torch.rand(3);np.random.rand(3)
def seed():random.seed(1151);torch.manual_seed(1151);np.random.seed(1151)
def enter(c):
    with c.evaluation_context(strict_content=True):return 'entered'
def generate(c):return c.pure_neural_generate_response(PROMPT,max_tokens=1)


def test_actual_distinct_owner_lifo_rng_nested_exception_exact():
    a,b=native_owner(1129),native_owner(1153)
    try:
        seed();start=(sha(a),sha(b));origin=rng()
        with a.evaluation_context(strict_content=True):
            assert rng()==origin;draw();intermediate=rng();assert intermediate!=origin
            with pytest.raises(RuntimeError,match='actual nested body failure'):
                with b.evaluation_context(strict_content=True):
                    assert rng()==intermediate;draw();assert rng()!=intermediate
                    raise RuntimeError('actual nested body failure')
            assert rng()==intermediate;require_evaluation_access(a);draw()
        assert rng()==origin and (sha(a),sha(b))==start
        assert enter(b)=='entered' and (sha(a),sha(b))==start
    finally:b.close();a.close()


def test_actual_foreign_distinct_owner_reject_before_snapshot_and_imprint_then_retry():
    a,b=native_owner(1163),native_owner(1171)
    try:
        seed();start=(sha(a),sha(b));origin=rng()
        with a.evaluation_context(strict_content=True):
            draw();intermediate=rng();copied=copy_context()
            with patch.object(b,'export_runtime_state',side_effect=AssertionError('foreign native snapshot reached')),\
                 patch.object(b,'_online_dopamine_imprint_from_user',side_effect=AssertionError('foreign native imprint reached')):
                with ThreadPoolExecutor(1) as pool:
                    for action in (lambda:enter(b),lambda:generate(b),lambda:copied.run(enter,b),lambda:copied.run(generate,b)):
                        with pytest.raises(RuntimeError,match='process RNG'):pool.submit(action).result(timeout=10)
                with pytest.raises(RuntimeError,match='process RNG'):Context().run(enter,b)
                with pytest.raises(RuntimeError,match='process RNG'):generate(b)
            assert rng()==intermediate
        assert rng()==origin and (sha(a),sha(b))==start
        with b.evaluation_context(strict_content=True):ordinary=generate(b)
        assert ordinary and (sha(a),sha(b))==start
    finally:b.close();a.close()


def test_actual_async_foreign_and_same_execution_ordinary_native_raw_parity():
    a,b=native_owner(1181),native_owner(1187)
    try:
        seed();start=(sha(a),sha(b));origin=rng()
        with b.evaluation_context(strict_content=True):ordinary=out_sha(generate(b))
        assert rng()==origin and (sha(a),sha(b))==start
        async def run():
            async def foreign():return enter(b)
            with a.evaluation_context(strict_content=True):
                with pytest.raises(RuntimeError,match='process RNG'):await asyncio.create_task(foreign())
                with b.evaluation_context(strict_content=True):return out_sha(generate(b))
        nested=asyncio.run(run());assert nested==ordinary and rng()==origin and (sha(a),sha(b))==start
    finally:b.close();a.close()


def test_actual_snapshot_failure_releases_process_lease_without_owner_change():
    a,b=native_owner(1193),native_owner(1201)
    try:
        seed();start=(sha(a),sha(b));origin=rng()
        with patch.object(a,'export_runtime_state',side_effect=RuntimeError('actual before-image failure')):
            with pytest.raises(RuntimeError,match='before-image failure'):enter(a)
        assert (sha(a),sha(b))==start and rng()==origin and enter(b)=='entered'
        assert (sha(a),sha(b))==start and rng()==origin
    finally:b.close();a.close()
