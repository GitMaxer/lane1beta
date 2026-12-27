"""Night Lab #01: malformed native RNG receipts must be rejected before restore."""
from __future__ import annotations

import random
import numpy as np
import pytest
import torch

from test_v19_spiking_language import tiny_core
from ziwago.organism.trainer_handoff import data_sha256


def _digest(core):
    return data_sha256(core.export_runtime_state())


def _core():
    random.seed(41); np.random.seed(41); torch.manual_seed(41)
    core = tiny_core()
    core.external_scco_epoch = 9
    return core


def _corrupt_rng(rng, bad):
    if bad == "torch_length": rng["torch"] = torch.zeros(3, dtype=torch.uint8)
    elif bad == "python_shape": rng["python"] = {"__sequence__": "tuple", "items": [3, [], None]}
    elif bad == "missing_cuda": del rng["cuda"]
    elif bad == "numpy_negative": rng["numpy"]["keys"][0] = -1
    elif bad == "numpy_wrap": rng["numpy"]["keys"][0] = 2**32
    elif bad == "numpy_fractional": rng["numpy"]["keys"] = rng["numpy"]["keys"].double() + .5
    elif bad == "numpy_cached_nan": rng["numpy"]["cached_gaussian"] = float("nan")
    else: raise AssertionError(bad)


@pytest.mark.parametrize("bad", ["torch_length", "python_shape", "missing_cuda", "numpy_negative", "numpy_wrap", "numpy_fractional", "numpy_cached_nan"])
def test_language_dynamic_rng_reject_before_any_native_write(bad):
    core = _core()
    # Distinct but genuine native trajectory snapshot; receiving cortex and SON
    # have moved on. A rejection must not transplant the earlier branch.
    snap = core.export_language_dynamic_state(include_synapse_matrices=False)
    core.son_column.running_thought_vec.fill_(.25)
    core.moe_cortex.columns[0].pyr.v_s.fill_(-42.)
    before = _digest(core); epoch = core.external_scco_epoch
    old_np = np.random.get_state()
    try:
        _corrupt_rng(snap["rng"], bad)
        with pytest.raises((TypeError, ValueError, RuntimeError), match="RNG"):
            core.load_language_dynamic_state(snap)
        assert _digest(core) == before
        assert core.external_scco_epoch == epoch
    finally:
        np.random.set_state(old_np)


@pytest.mark.parametrize("bad", ["numpy_negative", "numpy_wrap", "numpy_fractional", "numpy_cached_nan"])
def test_full_runtime_rng_admission_does_not_canonicalize_bad_receipt(bad):
    core = _core()
    snap = core.export_runtime_state()
    core.son_column.running_thought_vec.fill_(.75)
    before = _digest(core); epoch = core.external_scco_epoch
    old_np = np.random.get_state()
    try:
        _corrupt_rng(snap["rng"], bad)
        with pytest.raises(ValueError, match="NumPy RNG"):
            core.load_runtime_state(snap)
        assert _digest(core) == before
        assert core.external_scco_epoch == epoch
    finally:
        np.random.set_state(old_np)


def test_ordinary_native_rng_restore_reproduces_next_draws_and_owner_values():
    core = _core()
    # Cache a Gaussian, not just uniform state. The cache and all 624 words
    # must return exactly, not merely seed a fresh random stream.
    np.random.standard_normal()
    snap = core.export_language_dynamic_state(include_synapse_matrices=False)
    before = _digest(core)
    expected = (random.random(), torch.rand(3), np.random.standard_normal(5))
    random.random(); torch.rand(4); np.random.random(4)
    core.son_column.running_thought_vec.fill_(.125)
    core.load_language_dynamic_state(snap)
    assert _digest(core) == before
    observed = (random.random(), torch.rand(3), np.random.standard_normal(5))
    assert observed[0] == expected[0]
    assert torch.equal(observed[1], expected[1])
    assert np.array_equal(observed[2], expected[2])


@pytest.mark.parametrize("bad", ["position", "gauss_flag", "cached_overflow"])
def test_numpy_rng_geometry_preflight_on_temporary_receipt_only(bad):
    # Never install a corrupt iterator position in the process-wide generator.
    from ziwago.organism.flat import _validate_runtime_rng_state
    core = _core()
    snap = core.export_runtime_state()["rng"]
    before = _digest(core)
    if bad == "position": snap["numpy"]["pos"] = 625
    elif bad == "gauss_flag": snap["numpy"]["has_gauss"] = 2
    else: snap["numpy"]["cached_gaussian"] = 10**400
    with pytest.raises(ValueError, match="NumPy RNG"):
        _validate_runtime_rng_state(snap)
    assert _digest(core) == before
