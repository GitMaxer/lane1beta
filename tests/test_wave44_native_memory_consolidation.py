"""Native tiny/reduced Flat controls. Tags seeded only in a synthetic fixture."""
import copy
import random
import numpy as np
from types import SimpleNamespace
import pytest
import torch

from test_scco_integration import reduced
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from test_trace_first_trainer import tiny
from test_wave44_memory_consolidation import entry
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.organism.native_slot_bundle import export_native_bundle
from ziwago.scco.replay_qualification import select_balanced_capture
from tools.probes.memory_consolidation import RetentionCase, panel_sha256, run_experiment


@pytest.fixture(autouse=True)
def isolate_fixture_rng():
    # reduced() seeds process-wide generators and changes thread count.
    # Do not let a Wave44 fixture perturb subsequent Monte Carlo tests.
    before = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
              torch.get_num_threads())
    try:
        yield
    finally:
        random.setstate(before[0])
        np.random.set_state(before[1])
        torch.set_rng_state(before[2])
        torch.set_num_threads(before[3])


def test_native_preview_prefers_uncaptured_event_and_skips_noop():
    syn = GenesisSynapse(3, 2, USSynapseCfg(density=1., sign="exc"))
    syn.w_slow.fill_(.3)
    syn.w_fast.fill_(.2)
    syn.tag.fill_(1.)
    syn.w_fast[:, 0] = 0
    q = [dict(entry("a", 9.), columns=[dict(id=0, pre=torch.tensor([0., 1., 0.]))]),
         dict(entry("b", 2.), columns=[dict(id=0, pre=torch.tensor([1., 0., 0.]))]),
         dict(entry("b", 1.), columns=[dict(id=0, pre=torch.tensor([0., 0., 1.]))])]
    before = [t.clone() for t in (syn.w_slow, syn.w_fast, syn.tag)]
    cols = [SimpleNamespace(w_ff=syn)]
    idx, report = select_balanced_capture(cols, q, .1, {"a": 1})
    assert idx == 2 and report["records_checked"] == 2 and report["synapse_checks"] == 1
    assert report["predicted_l1"] > 0
    assert all(torch.equal(a, b) for a, b in zip(before, (syn.w_slow, syn.w_fast, syn.tag)))
    assert select_balanced_capture(cols, q, .1, {"a": 2, "b": 2})[0] is None


def test_balanced_config_is_opt_in_and_requires_qualification():
    assert "replay_balanced_enabled" not in vars(IntegrationConfig())
    with pytest.raises(ValueError):
        IntegrationConfig(replay_balanced_enabled=True)
    with pytest.raises(ValueError):
        IntegrationConfig(replay_qualification_enabled=True, replay_balanced_enabled=1)


def test_native_nrem_capture_records_real_transfer_and_fairness():
    c = reduced(2503)
    life = c.life
    life.cfg.replay_qualification_enabled = True
    life.cfg.replay_balanced_enabled = True
    life.cfg.replay_audit_enabled = True
    life.cfg.replay_interval_ms = 1
    life.sleep_report = {}
    cue = torch.ones(64)
    for event, loss in (("a", 100.), ("a", 50.), ("b", 1.)):
        out = life.tick(c, cue)
        receipt = entry(event)["learning_receipt"]
        receipt["loss"] = loss
        life.record_credit(c, cue, out, loss, learning_receipt=receipt)
    assert len(life.replay) == 3
    c.chemistry.request_sleep()
    life.last_replay_ms = life.last_replay_scan_ms = -1000.
    for expected in ("a", "b"):
        # Synthetic readiness fixture; the physical NREM tick and transfer
        # are real, but this is not evidence that a learned language fact persists.
        for col in c.moe_cortex.columns:
            col.w_ff.tag.copy_(col.w_ff.mask)
            col.w_ff.w_fast.copy_(col.w_ff.mask.float() * .1)
        life.tick(c, torch.zeros(64))
        assert life._balanced_replay_event_counts[expected] == 1
    assert len(life.replay) == 1 and life.replay[0]["learning_receipt"]["event_id"] == "a"
    report = life.sleep_report
    assert report["cortical_replay_balance"]["event_counts"] == {"a": 1, "b": 1}
    assert report["cortical_tagged_replay"]["applied_transfer_l1"] > 0
    assert report["cortical_tagged_replay_audit"]["consumed_without_transfer"] == 0
    assert report["cortical_tagged_replay_audit"]["changes_outside_cue"] == 0


def test_matched_native_sleep_probe_restores_tiny_anchor(tiny, tmp_path):
    cfg = copy.deepcopy(tiny.life.cfg)
    cfg.language_full_window = True
    cfg.ticks_per_token = 2
    tiny.enable_integrated_organism(cfg)
    cases = (RetentionCase("old", "family", "What neurons", ("integrate",)),)
    path = tmp_path / "memory-anchor.pt"
    anchor = save_trace_anchor(tiny, path)
    before = export_native_bundle(tiny)["export_sha256"]
    report = run_experiment(tiny, cases, expected_panel_sha256=panel_sha256(cases),
                            anchor_path=path, anchor_receipt=anchor, disposable=True,
                            sleep_ticks=1, max_tokens=3, max_seconds=180.)
    assert report["source_restored"] and report["control_clear"] and not report["release_permitted"]
    assert report["status"] == "INCONCLUSIVE_NO_NATURAL_WAKE"
    assert all(r["physical_ticks"] == 1 and r["recall"]["old"]["status"] == "unavailable"
               for r in report["arms"].values())
    assert export_native_bundle(tiny)["export_sha256"] == before
    assert "replay_balanced_enabled" not in vars(tiny.life.cfg)
