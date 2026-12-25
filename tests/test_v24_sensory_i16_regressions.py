from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TESTS = ROOT / "tests"
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.thalamus.relay import ThalamusFO, ThalamicHO
from ziwago.thalamus.trn import TRN


def _small_encoder(tmp_path: Path) -> CompositionalVSABPEEncoder:
    vocab = {"a": 0, "b": 1, "ab": 2, "orphan": 4, "orphanb": 5}
    vocab_path = tmp_path / "vocab.json"
    merges_path = tmp_path / "merges.txt"
    vocab_path.write_text(json.dumps(vocab), encoding="utf-8")
    merges_path.write_text(
        "#version: 0.2\na b\norphan b\n", encoding="utf-8")
    return CompositionalVSABPEEncoder(
        str(vocab_path), str(merges_path), n_base=2, n_sdr=32,
        n_modules=4, active_per_module=2, d_out=8, seed=7)


def test_unresolved_bpe_ids_do_not_modulo_alias_base_or_partial_tree(tmp_path):
    encoder = _small_encoder(tmp_path)

    # Token 4 has no merge tree. Token 5 has one unresolved child and one
    # ordinary base child. Both must keep their own identity rather than map
    # to token 0/1 through ``token_id % n_base``.
    assert encoder.decompose_to_base_tokens(4) == [4]
    assert encoder.decompose_to_base_tokens(5) == [4, 1]
    unresolved = encoder.encode_token_id(4)
    partial_tree = encoder.encode_token_id(5)
    base_zero = encoder.encode_token_id(0)
    base_one = encoder.encode_token_id(1)

    assert int(unresolved.sum()) == 8
    assert int(partial_tree.sum()) == 8
    assert not torch.equal(unresolved, base_zero)
    assert not torch.equal(partial_tree, base_one)
    assert not torch.equal(unresolved, partial_tree)
    assert not torch.equal(
        encoder.project_token_to_cortex(4), encoder.project_token_to_cortex(0))


@pytest.mark.parametrize(
    ("silent_ticks", "expected_wake"),
    [(0, False), (10, False), (49, False), (50, False), (51, True), (100, True)],
)
def test_fo_detects_reactivation_from_pre_event_silence(silent_ticks, expected_wake):
    fo = ThalamusFO(1)
    fo.gate = torch.ones(1)
    silence = torch.zeros(1, 1)
    for _ in range(silent_ticks):
        fo.step(silence, ach=0.4, ne=0.3)

    tonic_comparison = 0.1
    out = fo.step(torch.full((1, 1), tonic_comparison), ach=0.4, ne=0.3)

    assert fo.telemetry["wake_after_silence"] is expected_wake
    assert float(fo.silence_ms[0]) == 0.0
    if expected_wake:
        assert fo.telemetry["burst_cause"] == "silence_onset"
        assert fo.mode == "burst"
        assert float(out.abs().max()) > tonic_comparison
    else:
        assert fo.mode == "tonic"
        torch.testing.assert_close(out, torch.full((1, 1), tonic_comparison))


def test_trn_l6_dc_tracks_cortical_feedback_not_the_combined_input():
    sensory = torch.full((8,), 0.6)
    low_l6 = TRN(8)
    high_l6 = TRN(8)

    low_l6.step(torch.full((8,), 0.2), sensory_drive=sensory)
    high_l6.step(torch.full((8,), 0.6), sensory_drive=torch.full((8,), 0.2))

    # The combined sensory+L6 amplitude is 0.8 in both cases. The DC state
    # must nevertheless follow only the L6 source, not that combined value.
    torch.testing.assert_close(low_l6.l6_dc, torch.full((8,), 0.001))
    torch.testing.assert_close(high_l6.l6_dc, torch.full((8,), 0.003))

    sensory_only = TRN(8)
    for _ in range(20):
        sensory_only.step(torch.zeros(8), sensory_drive=sensory)
    torch.testing.assert_close(sensory_only.l6_dc, torch.zeros(8))


def test_closed_higher_order_relay_clears_previous_winner_telemetry():
    relay = ThalamicHO(n_in=8, n_out=4)
    drive = torch.arange(8, dtype=torch.float32).unsqueeze(0)
    relay.step(drive, bg_release=1.0)
    assert bool(relay.winner_mask.any())

    closed = relay.step(torch.zeros_like(drive), bg_release=0.0)
    assert torch.equal(closed, torch.zeros_like(closed))
    assert torch.equal(relay.winner_mask, torch.zeros_like(relay.winner_mask))


def test_legacy_trn_dc_migration_resets_mixed_source_baseline_and_reports_it():
    from test_v19_spiking_language import tiny_core

    core = tiny_core()
    trn = core.life.trn
    trn.l6_dc.fill_(0.25)
    del trn.l6_dc_semantics_version

    report = core.apply_restore_migrations()

    torch.testing.assert_close(trn.l6_dc, torch.zeros_like(trn.l6_dc))
    migration = report["integrated_metabolic_observation"][
        "trn_l6_dc_source_semantics"]
    assert migration["from_version"] == 1
    assert migration["to_version"] == 2
    assert migration["weights_changed"] is False


def test_compiled_vsa_projection_exact_base_composed_and_unresolved(tmp_path):
    _small_encoder(tmp_path)
    encoder=CompositionalVSABPEEncoder(str(tmp_path/"vocab.json"),str(tmp_path/"merges.txt"),
                                      n_base=2,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=7)
    ids=[5,4,0,2,1,3,5,0]
    orig=torch.stack([encoder.project_token_to_cortex(i) for i in ids])
    base=encoder.base_active_bins.clone()
    weights=encoder.w_proj.clone()
    actual=encoder.compile_cortical_table(ids)
    assert torch.equal(actual,orig)
    assert torch.equal(encoder.base_active_bins,base)
    assert torch.equal(encoder.w_proj,weights)
    assert encoder.compile_cortical_table([]).shape==(0,encoder.d_out)
