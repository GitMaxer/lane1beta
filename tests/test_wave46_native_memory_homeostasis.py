"""Wave46 native tick controls and short disposable full cycles; fixture only."""
import copy
import pytest
import torch

from test_scco_integration import reduced
from test_trace_first_trainer import tiny, _corpus
from test_wave45_native_memory_resilience import isolate_fixture_rng, _enable, _credit, _seed_ready
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.organism.native_slot_bundle import export_native_bundle
from ziwago.scco.replay_balance import event_identity, nrem_bout_marker
from tools.probes.memory_consolidation import RetentionCase, panel_sha256, HOMEOSTASIS_ARMS
from tools.probes.memory_homeostasis import run_homeostasis_experiment


def test_native_homeostasis_opt_in_and_mutable_validation():
    assert "replay_homeostasis_enabled" not in vars(IntegrationConfig())
    with pytest.raises(ValueError):
        IntegrationConfig(replay_homeostasis_enabled=True)
    with pytest.raises(ValueError):
        IntegrationConfig(replay_homeostasis_enabled=1, replay_qualification_enabled=True,
                          replay_balanced_enabled=True, replay_resilience_enabled=True)
    c = reduced(4600)
    assert "replay_homeostasis" not in c.life.telemetry(c)
    c.life.cfg.replay_homeostasis_enabled = True
    tick = c.chemistry.tick
    with pytest.raises(ValueError, match="requires resilient"):
        c.life.tick(c, torch.zeros(64))
    assert c.chemistry.tick == tick


def test_native_energy_and_cadence_hold_preserve_queue_cooldown_and_clock():
    c = reduced(4601)
    life, chem = c.life, c.chemistry
    _enable(life, True)
    life.cfg.replay_homeostasis_enabled = True
    life.cfg.replay_capacity = 2
    life.sleep_report = {}
    _credit(c, "a", 9.)
    _credit(c, "b", 1.)
    chem.request_sleep()
    life.last_replay_ms = life.last_replay_scan_ms = -1000.
    life._balanced_replay_bout = nrem_bout_marker(chem.phase_events)
    life._balanced_replay_event_counts = {}
    life._replay_retry_deferred_event = "a"
    chem.zone_atp.fill_(.05)
    chem.zone_ado.zero_()
    _seed_ready(c)
    life.tick(c, torch.zeros(64))
    assert [event_identity(r) for r in life.replay] == ["a", "b"]
    assert life.last_replay_scan_ms == -1000. and life.last_replay_ms == -1000.
    assert life._balanced_replay_event_counts == {}
    assert life._replay_retry_deferred_event == "a"
    assert life.sleep_report["cortical_replay_homeostasis"]["reasons"] == {"energy_hold": 1}
    chem.zone_atp.fill_(.95)
    chem.zone_ado.zero_()
    _seed_ready(c)
    life.tick(c, torch.zeros(64))
    assert life._balanced_replay_event_counts == {"b": 1}
    assert [event_identity(r) for r in life.replay] == ["a"]
    assert life._replay_retry_deferred_event is None
    scan = life.last_replay_scan_ms
    _seed_ready(c)
    life.tick(c, torch.zeros(64))
    assert life.last_replay_scan_ms == scan
    assert [event_identity(r) for r in life.replay] == ["a"]
    assert life.sleep_report["cortical_replay_homeostasis"]["reasons"]["cadence_hold"] == 1
    _seed_ready(c)
    life.tick(c, torch.zeros(64))
    assert life._balanced_replay_event_counts == {"a": 1, "b": 1}
    assert not life.replay
    report = life.telemetry(c)["replay_homeostasis"]
    assert report["reasons"] == {"energy_hold": 1, "scan": 2, "cadence_hold": 1}
    assert life.sleep_report["cortical_tagged_replay_audit"]["consumed_without_transfer"] == 0


def _tiny_anchor(tiny, tmp_path, *, short_phases, engineered_threshold=True):
    cfg = copy.deepcopy(tiny.life.cfg)
    cfg.language_full_window = True
    cfg.ticks_per_token = 2
    cfg.replay_interval_ms = 1
    tiny.enable_integrated_organism(cfg)
    for token in range(32):
        tiny._id_to_token_raw.setdefault(token, f" fixture{token}")
    for col in tiny.moe_cortex.columns:
        col.pyr.cfg.stochastic = False
        if engineered_threshold:
            col.pyr.theta.fill_(-80.)
            col.pyr.theta_base.fill_(-80.)
    if short_phases:
        # Explicit engineered fixture: real physiology transitions with
        # shorter configured dwell, no forced wake or fabricated phase rows.
        chem = tiny.chemistry
        chem.physiology_cfg.nrem_min_ms = 3.
        chem.physiology_cfg.rem_duration_ms = 2.
        chem.physiology_cfg.atp_wake_threshold = .5
        chem.process_s = 0.
        chem.vlpo = 0.
        chem.s.ox = .6
        chem.zone_atp.fill_(.95)
        chem.zone_ado.zero_()
    corpus = _corpus()
    train = corpus.shard("train")
    keys = [train[0].key, train[-1].key]
    cases = (RetentionCase("protected", "old_family", "What neurons", ("integrate",)),)
    path = tmp_path / "homeostasis-anchor.pt"
    anchor = save_trace_anchor(tiny, path)
    return corpus, keys, cases, path, anchor


def test_native_five_arm_two_full_short_cycles_exact_rollback(tiny, tmp_path):
    corpus, keys, cases, path, anchor = _tiny_anchor(tiny, tmp_path, short_phases=True)
    before = export_native_bundle(tiny)["export_sha256"]
    report = run_homeostasis_experiment(
        tiny, corpus, keys, cases,
        expected_corpus_sha256=corpus.manifest["records_sha256"],
        expected_panel_sha256=panel_sha256(cases), anchor_path=path,
        anchor_receipt=anchor, disposable=True, capacity=2, sleep_ticks=8, cycles=2,
        max_tokens=3, max_training_ticks=256, max_seconds=180.)
    assert report["source_restored"] and not report["release_permitted"]
    assert set(report["arms"]) == set(HOMEOSTASIS_ARMS)
    assert report["matched_training_receipts_and_ticks"]
    assert report["matched_native_trainable_weights"]
    assert report["cycle_screen"]["matched_natural_cycles"]
    for row in report["arms"].values():
        assert row["physical_ticks"] == 16
        assert len(row["cycles"]) == 2
        for cycle in row["cycles"]:
            assert cycle["natural_cycle"] and cycle["end_phase"] == "awake"
            assert cycle["physical_ticks"] == 8
            assert set(cycle["train_recall"]) == set(keys)
            assert cycle["min_zone_atp"] >= 0
        assert row["cycles"][1]["start_tick"] == row["cycles"][0]["start_tick"] + 8
    assert export_native_bundle(tiny)["export_sha256"] == before
    assert "replay_homeostasis_enabled" not in vars(tiny.life.cfg)


def test_native_censored_short_budget_does_not_force_second_sleep(tiny, tmp_path):
    corpus, keys, cases, path, anchor = _tiny_anchor(tiny, tmp_path, short_phases=False)
    before = export_native_bundle(tiny)["export_sha256"]
    report = run_homeostasis_experiment(
        tiny, corpus, keys, cases,
        expected_corpus_sha256=corpus.manifest["records_sha256"],
        expected_panel_sha256=panel_sha256(cases), anchor_path=path,
        anchor_receipt=anchor, disposable=True, capacity=2, sleep_ticks=1, cycles=2,
        max_tokens=3, max_training_ticks=256, max_seconds=180.)
    assert report["source_restored"] and not report["release_permitted"]
    assert not report["cycle_screen"]["matched_natural_cycles"]
    for row in report["arms"].values():
        assert len(row["cycles"]) == 1 and row["physical_ticks"] == 1
        assert row["cycles"][0]["recall"]["protected"]["status"] == "unavailable"
    assert report["status"].startswith("INCONCLUSIVE")
    assert export_native_bundle(tiny)["export_sha256"] == before
