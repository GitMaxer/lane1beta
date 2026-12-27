"""Wave38: temporal readout, diagnostic finite gates, and anchor write admission."""
import math

import pytest
import torch

from ziwago.config import HippocampusCfg
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.memory.dual_hippocampus import DualHippocampus, MergedLaplaceBank, NoveltyArbiter
from ziwago.memory.hippocampus import Hippocampus
from ziwago.organism.trainer_handoff import data_sha256


def _sha(x):
    return data_sha256(export_runtime_tree(x))


def _hippo():
    return Hippocampus(HippocampusCfg(n_ec=32, n_dg=96, n_ca3=64), seed=5)


def test_two_scale_laplace_elapsed_uses_distinct_decay_constants():
    bank = MergedLaplaceBank(1, num_scales=2)
    bank.step(torch.ones(1, 1))
    for age in range(1, 7):
        bank.step(torch.zeros(1, 1))
        assert bank.estimate_elapsed_time(0) == pytest.approx(age, abs=1e-4)


def test_elapsed_fp16_epsilon_promotion_and_overflow_fallback_read_only():
    bank = MergedLaplaceBank(1, num_scales=8)
    bank.reset_state(dtype=torch.float16)
    bank.state[-1, 0, 0] = 1
    before = _sha(bank)
    assert math.isfinite(bank.estimate_elapsed_time(0))
    assert bank.estimate_elapsed_time(0) > 0
    assert _sha(bank) == before

    bank.reset_state(dtype=torch.float32)
    bank.state[-1, 0, 0] = 1e38
    before = _sha(bank)
    t = bank.estimate_elapsed_time(0)
    assert math.isfinite(t) and t > 0
    assert _sha(bank) == before


@pytest.mark.parametrize("kwargs", [
    {"ec_similarity": float("nan")},
    {"ec_similarity": 0.7, "mismatch": float("inf")},
    {"ec_similarity": 0.7, "novelty_da": float("nan")},
    {"ec_similarity": 0.7, "novelty_ne": float("inf")},
    {"ec_similarity": 0.7, "entropy": float("nan")},
])
def test_arbiter_nonfinite_data_cannot_report_confident_accept(kwargs):
    with pytest.raises(ValueError, match="finite"):
        NoveltyArbiter().decide(**kwargs)


def test_public_dual_tick_invalid_entropy_preflight_precedes_physical_clock():
    d = DualHippocampus(_hippo().cfg, input_dim=32, seed=5)
    before = _sha(d)
    with pytest.raises(ValueError, match="Entropy"):
        d.tick(torch.ones(1, 32), 0.8, 0.1, entropy=float("nan"))
    assert _sha(d) == before


@pytest.mark.parametrize("kwargs", [
    {"pre_clause_trace": torch.ones(2)},
    {"ec_word": torch.full((32,), float("nan"))},
    {"ec_word": torch.zeros(1, 31)},
    {"ec_word": torch.full((32,), 1e100, dtype=torch.float64)},
    {"valence": float("nan")},
    {"valence": 1e300},
    {"salience": float("nan")},
    {"word_id": -1},
    {"learn": 1},
])
def test_invalid_semantic_anchor_admission_does_not_change_owner_or_prototypes(kwargs):
    h = _hippo()
    args = {"word_id": 2, "ec_word": torch.ones(32)}
    args.update(kwargs)
    before = _sha(h)
    with pytest.raises(ValueError):
        h.anchor_or_update_word_concept(**args)
    assert _sha(h) == before


def test_anchor_trace_dtype_mismatch_cannot_partially_commit():
    h = _hippo()
    before = _sha(h)
    with pytest.raises(ValueError):
        h.anchor_or_update_word_concept(2, torch.ones(32),
                                        pre_clause_trace=torch.ones(h.n_concepts, dtype=torch.float64))
    assert _sha(h) == before


def test_valid_anchor_and_native_concept_tick_are_still_active():
    h = _hippo()
    before = _sha(h)
    winner = h.anchor_or_update_word_concept(2, torch.ones(32),
                                             pre_clause_trace=torch.ones(h.n_concepts))
    assert h.concept_word_anchors[2] == winner
    assert _sha(h) != before
    h.step(torch.arange(32).float(), ach=0.8, adenosine=0.1)
    assert h.tick_n == 1
    assert torch.isfinite(h.last_concept_vec).all()
