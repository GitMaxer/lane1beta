"""Small actual runtime checkpoint fixtures, not a language-quality test."""
import copy
import os
import random

import numpy as np
import pytest
import torch

from ziwago.organism.trainer_handoff import HandoffError, data_sha256
from ziwago.organism.native_slot_bundle import export_native_bundle
from ziwago.organism.trace_anchor import (
    save_trace_anchor, preflight_trace_anchor, restore_trace_anchor,
)


@pytest.fixture
def core():
    # Real Flat runtime serialization with actual MoE/SLL/chemistry but tiny
    # fixture tokenizer and limited dimensions. No production checkpoint.
    from test_v19_spiking_language import tiny_core
    c = tiny_core()
    c.spiking_language_loop.ensure_tokens([0, 1, 2, 31])
    c.external_scco_epoch = 13
    return c


def test_trace_anchor_exact_roundtrip_private_atomic(core, tmp_path):
    p = tmp_path / "private.pt"
    before = export_native_bundle(core)["original"]
    receipt = save_trace_anchor(core, p)
    assert receipt["anchor"] == before
    if os.name == "posix":
        assert p.stat().st_mode & 0o777 == 0o600
    checked = preflight_trace_anchor(core, p, receipt)
    assert checked["restore_verified"] and checked["anchor"] == before
    assert export_native_bundle(core)["original"] == before
    assert core.external_scco_epoch == 13
    with pytest.raises(FileExistsError):
        save_trace_anchor(core, p)
    assert not list(tmp_path.glob(".trace-anchor-*"))


def test_restore_disposable_exact_rng_no_rebase(core, tmp_path):
    p = tmp_path / "private.pt"
    receipt = save_trace_anchor(core, p)
    # Perturb the actual same recipient's state; a mere seed match cannot pass
    # preflight. Only the explicit disposable checkpoint restore API can recover.
    random.random(); np.random.rand(); torch.rand(())
    core._vec64_cache[0].add_(.125)
    changed = data_sha256(core.export_runtime_state())
    assert changed != receipt["anchor"]["runtime_sha256"]
    with pytest.raises(HandoffError, match="not the exact paused anchor"):
        preflight_trace_anchor(core, p, receipt)
    with pytest.raises(HandoffError, match="Explicit disposable"):
        restore_trace_anchor(core, p, receipt)
    assert data_sha256(core.export_runtime_state()) == changed
    restored = restore_trace_anchor(core, p, receipt, disposable=True)
    assert restored["restore_verified"] and not restored["assimilation_claimed"]
    assert export_native_bundle(core)["original"] == receipt["anchor"]


def test_anchor_tamper_permissions_and_static_identity(core, tmp_path):
    p = tmp_path / "private.pt"
    receipt = save_trace_anchor(core, p)
    wrong = copy.deepcopy(receipt)
    wrong["anchor"]["runtime_source_sha256"] = "e" * 64
    with pytest.raises(HandoffError, match="source"):
        preflight_trace_anchor(core, p, wrong)
    if os.name == "posix":
        p.chmod(0o644)
        with pytest.raises(HandoffError, match="owner-only"):
            preflight_trace_anchor(core, p, receipt)
        p.chmod(0o600)
    with p.open("ab") as f:
        f.write(b"tamper")
    with pytest.raises(HandoffError, match="digest/size"):
        preflight_trace_anchor(core, p, receipt)
    assert export_native_bundle(core)["original"] == receipt["anchor"]


def test_trace_preflight_late_restore_failure_rolls_back(core, tmp_path, monkeypatch):
    p = tmp_path / "private.pt"
    receipt = save_trace_anchor(core, p)
    original_load = core.load_runtime_state

    def corrupt(*a, **k):
        original_load(*a, **k)
        core._vec64_cache[0].add_(.25)
    monkeypatch.setattr(core, "load_runtime_state", corrupt)
    # A successful loader return without exact post-restore equality is not
    # a pass; the real native checkpoint transaction repairs the before-image.
    with pytest.raises(HandoffError, match="not the exact paused anchor"):
        preflight_trace_anchor(core, p, receipt)
    assert export_native_bundle(core)["original"] == receipt["anchor"]
    assert core.external_scco_epoch == 13
