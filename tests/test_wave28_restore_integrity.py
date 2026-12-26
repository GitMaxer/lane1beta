"""CPU regressions for pending prediction credit and bit-exact restore."""
from pathlib import Path

import pytest
import torch

from test_v19_spiking_language import tiny_core
from ziwago.cortex.moe_cortex import (
    SparselyGatedCorticalMoE, load_runtime_tree, _runtime_tensor_bytes_equal,
)
from ziwago.cortex.spiking_language import _PREDICTIONS, without_prediction_credit
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.organism.flat import _restore_runtime_tensor_backup, _write_runtime_tensor_backups
from ziwago.organism.trainer_handoff import data_sha256


def _pending(core):
    core.moe_cortex = SparselyGatedCorticalMoE(n_columns=2, neurons_per_column=128,
                                              n_in=64, seed=19)
    loop = core.spiking_language_loop = CoincidenceLanguageLoop(core.moe_cortex)
    loop.ensure_tokens([1, 2])
    # Controlled real cortical afferents: produce an eventful Mesh prediction,
    # not a mocked score or an eventless receipt.
    for col in core.moe_cortex.columns:
        col.pyr.cfg.stochastic = False
        col.pyr.cfg.c_m = .1
        col.dendrite.w_syn.zero_()
        col.dendrite.alpha.zero_()
        col.w_ff.w_slow.zero_()
        col.w_ff.w_fast.zero_()
        col.w_ff.mask.fill_(True)
        col.w_ff.enable_block_sparse = False
        col.w_ff.w_slow[:, 3] = 5.
        col.w_rec.w_slow.zero_()
        col.w_fb.w_slow.zero_()
    out = core.moe_cortex.step(torch.eye(64)[3], learn=False)
    out.language_onset = True
    loop.predict(out, loop.token_ids)
    return loop, out


def test_pending_credit_refuses_public_restore_and_still_consumable():
    core = tiny_core()
    try:
        loop, out = _pending(core)
        receipt = _PREDICTIONS[loop]
        state = core.export_runtime_state()
        digest = data_sha256(state)
        dynamic = core.export_language_dynamic_state()
        branch = core.fork_language_branch_state(dynamic)
        for attempt in (
            lambda: loop.load_state_dict({"architecture_id": "invalid"}),
            lambda: loop.load_state_dict(loop.export_state_dict()),
            lambda: loop.load_dynamic_state_dict(loop.export_dynamic_state_dict()),
            lambda: core.load_runtime_state(state),
            lambda: core.load_runtime_state(state, _transactional=False),
            lambda: core.load_language_dynamic_state(dynamic),
            lambda: core.load_language_branch_state(branch),
            lambda: core.load_self_contained_checkpoint(Path('not-read.pt')),
            lambda: core.load_knowledge_pack(Path('not-read.pt')),
            lambda: core.pure_neural_generate_response('not-processed'),
        ):
            with pytest.raises(RuntimeError, match="outstanding SLL prediction credit"):
                attempt()
            assert _PREDICTIONS[loop] is receipt
            assert data_sha256(core.export_runtime_state()) == digest
        assert loop.last_spike_nonzero
        projector_before = loop.w_projector.clone()
        assert loop.learn(out, 1, loop.token_ids)["updated"] is True
        assert not torch.equal(loop.w_projector, projector_before)
        assert loop not in _PREDICTIONS
        current = core.export_runtime_state()
        core.load_runtime_state(current)
        assert data_sha256(core.export_runtime_state()) == data_sha256(current)
    finally:
        core.close()


def test_native_read_only_distribution_never_leaves_pending_credit():
    core = tiny_core()
    try:
        loop = core.spiking_language_loop
        loop.ensure_tokens([1, 2, 31])
        initial = core.export_language_dynamic_state()
        ids, _, _, _ = core._language_token_distribution(torch.ones(64)/8, [], 0,
                                                            use_tdr=False)
        assert ids == loop.token_ids
        assert loop not in _PREDICTIONS
        assert loop.learning_enabled  # not obtained by changing feature-path flag
        core.load_language_dynamic_state(initial)
    finally:
        core.close()


def test_read_only_credit_scope_is_exact_loop_local_and_nestable():
    from test_coincidence_sll import _loop, _out
    first, second = _loop(), _loop(seed=20)
    first.ensure_tokens([1, 2])
    second.ensure_tokens([1, 2])
    with without_prediction_credit(first):
        first.predict(_out(), first.token_ids)
        assert first not in _PREDICTIONS
        with without_prediction_credit(first):
            first.predict(_out(), first.token_ids)
            assert first not in _PREDICTIONS
            second.predict(_out(), second.token_ids)
            assert second in _PREDICTIONS
        assert first not in _PREDICTIONS
        assert second in _PREDICTIONS
    first.predict(_out(), first.token_ids)
    assert first in _PREDICTIONS
    assert second in _PREDICTIONS


@pytest.mark.parametrize('noncontiguous', [False, True])
def test_restore_signed_zero_and_distinct_nan_payload_bytes(noncontiguous):
    old = torch.tensor([[0, 0x7FC01234], [0, 0x7FC01234]], dtype=torch.int32).view(torch.float32)
    saved = torch.tensor([[-2147483648, 0x7FC05678], [0, 0x7FC01234]],
                         dtype=torch.int32).view(torch.float32)
    if noncontiguous:
        old, saved = old.t(), saved.t()
    before = old._version
    actual = load_runtime_tree(old, saved, _reuse_current_tensors=True)
    assert actual is old and old._version > before
    assert _runtime_tensor_bytes_equal(actual, saved)
    assert data_sha256(actual) == data_sha256(saved)
    # Equal NaN payloads need no needless version increments.
    version = actual._version
    load_runtime_tree(actual, saved, _reuse_current_tensors=True)
    assert actual._version == version


def test_disk_rollback_verifies_nan_payload_and_signed_zero_bytes(tmp_path):
    before = torch.tensor([-2147483648, 0x7FC05678], dtype=torch.int32).view(torch.float32)
    target = before.clone()
    path = tmp_path / 'rollback.bin'
    metadata = _write_runtime_tensor_backups({id(target): (target, target._version)}, path)
    target.zero_()
    _restore_runtime_tensor_backup(target, path, metadata[id(target)])
    assert data_sha256(target) == data_sha256(before)
    assert _runtime_tensor_bytes_equal(target, before)
