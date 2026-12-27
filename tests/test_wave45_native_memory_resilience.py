"""Actual Flat runtime paths, small fixtures only; no trained-memory proof."""
import copy
import random
import numpy as np
import pytest
import torch

from test_scco_integration import reduced
from test_trace_first_trainer import tiny, _corpus
from test_wave44_memory_consolidation import entry
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.organism.native_slot_bundle import export_native_bundle
from ziwago.scco.replay_balance import event_identity
from ziwago.scco.replay_resilience import queue_coverage
from tools.probes.memory_consolidation import RetentionCase, panel_sha256
from tools.probes.memory_resilience import run_resilience_experiment


@pytest.fixture(autouse=True)
def isolate_fixture_rng():
    before = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
              torch.get_num_threads())
    try:
        yield
    finally:
        random.setstate(before[0])
        np.random.set_state(before[1])
        torch.set_rng_state(before[2])
        torch.set_num_threads(before[3])


def _enable(life, resilience):
    life.cfg.replay_qualification_enabled = True
    life.cfg.replay_balanced_enabled = True
    life.cfg.replay_resilience_enabled = resilience
    life.cfg.replay_audit_enabled = True
    life.cfg.meta_replay_priority_enabled = False
    life.cfg.replay_interval_ms = 1


def _credit(c, event, loss, offset=0):
    cue = torch.ones(64)
    out = c.life.tick(c, cue)
    r = None if event is None else entry(event, offset=offset)["learning_receipt"]
    if r is not None:
        r["loss"] = loss
    c.life.record_credit(c, cue, out, loss, learning_receipt=r)


def _seed_ready(c):
    # Synthetic tag fixture; native physical tick and capture remain real.
    for col in c.moe_cortex.columns:
        col.w_ff.tag.copy_(col.w_ff.mask)
        col.w_ff.w_fast.copy_(col.w_ff.mask.float() * .1)


def test_native_config_opt_in_and_default_legacy_snapshot():
    assert "replay_resilience_enabled" not in vars(IntegrationConfig())
    for kwargs in (dict(replay_resilience_enabled=True),
                   dict(replay_resilience_enabled=1, replay_qualification_enabled=True,
                        replay_balanced_enabled=True)):
        with pytest.raises(ValueError):
            IntegrationConfig(**kwargs)


def test_native_awake_pressure_preserves_addressed_queue_without_weight_changes():
    results = {}
    for resilient in (False, True):
        c = reduced(4503)
        life = c.life
        _enable(life, resilient)
        life.cfg.replay_capacity = 3
        for event, loss in (("rare1", 1.), ("rare2", 2.), ("long", 100.),
                            ("long", 50.), ("long", 40.), ("long", 120.), (None, 500.)):
            _credit(c, event, loss)
        results[resilient] = (queue_coverage(life.replay),
                              [(col.w_ff.w_slow.clone(), col.w_ff.w_fast.clone())
                               for col in c.moe_cortex.columns])
        if resilient:
            assert {event_identity(e) for e in life.replay} == {"rare1", "rare2", "long"}
            admission = life.telemetry(c)["replay_resilience"]["admission"]
            assert admission["attempts"] == 7 and admission["admitted"] == 4
            assert admission["rejected"] == 3 and admission["evicted_existing"] == 1
            assert admission["lost_preexisting_events"] == 0
            assert life.replay_evictions == 1
        else:
            assert "replay_resilience" not in life.telemetry(c)
            assert life.replay_evictions == 4
    assert results[False][0]["distinct_events"] == 1
    assert results[True][0]["distinct_events"] == 3
    assert all(torch.equal(a, b) for old, new in zip(results[False][1], results[True][1])
               for a, b in zip(old, new))


def test_native_zero_after_preview_defers_one_scan_then_retries(monkeypatch):
    from ziwago.scco import replay_qualification as rq
    c = reduced(2503)
    life = c.life
    _enable(life, True)
    life.sleep_report = {}
    _credit(c, "a", 100.)
    _credit(c, "b", 1.)
    c.chemistry.request_sleep()
    life.last_replay_ms = life.last_replay_scan_ms = -1000.
    _seed_ready(c)
    real_capture = rq.qualified_capture
    # Controlled invalidation AFTER the real preview, with the real capture
    # at factor zero. No forged transfer or biological claim.
    with monkeypatch.context() as m:
        m.setattr(rq, "qualified_capture",
                  lambda syn, cue, factor, return_stats=True: real_capture(
                      syn, cue, 0., return_stats=return_stats))
        life.tick(c, torch.zeros(64))
    assert len(life.replay) == 2 and life._balanced_replay_event_counts == {}
    assert life._replay_retry_deferred_event == "a"
    assert life.sleep_report["cortical_replay_balance"]["zero_transfer_requeued"] == 1
    _seed_ready(c)
    life.tick(c, torch.zeros(64))
    assert life._balanced_replay_event_counts == {"b": 1}
    assert [event_identity(e) for e in life.replay] == ["a"]
    assert life._replay_retry_deferred_event is None
    assert life.sleep_report["cortical_replay_qualification"]["retry_deferred_records"] == 1
    _seed_ready(c)
    life.tick(c, torch.zeros(64))
    assert life._balanced_replay_event_counts == {"a": 1, "b": 1}
    assert not life.replay
    assert life.sleep_report["cortical_tagged_replay_audit"]["consumed_without_transfer"] == 0


def test_native_matched_train_pressure_and_short_nrem_rollback(tiny, tmp_path):
    cfg = copy.deepcopy(tiny.life.cfg)
    cfg.language_full_window = True
    cfg.ticks_per_token = 2
    tiny.enable_integrated_organism(cfg)
    # The tiny fixture hashes strings to 0..30, but its original text
    # vocabulary only names a subset. Complete the synthetic tokenizer
    # inventory before anchoring, without relaxing real trainer validation.
    for token in range(32):
        tiny._id_to_token_raw.setdefault(token, f" fixture{token}")
    # Event-rich fixture; actual spiking training determines receipts.
    for col in tiny.moe_cortex.columns:
        col.pyr.cfg.stochastic = False
        col.pyr.theta.fill_(-80.)
        col.pyr.theta_base.fill_(-80.)
    corpus = _corpus()
    train = corpus.shard("train")
    keys = [train[0].key, train[-1].key]
    cases = (RetentionCase("protected", "old_family", "What neurons", ("integrate",)),)
    path = tmp_path / "resilience-anchor.pt"
    anchor = save_trace_anchor(tiny, path)
    before = export_native_bundle(tiny)["export_sha256"]
    report = run_resilience_experiment(
        tiny, corpus, keys, cases,
        expected_corpus_sha256=corpus.manifest["records_sha256"],
        expected_panel_sha256=panel_sha256(cases), anchor_path=path,
        anchor_receipt=anchor, disposable=True, capacity=2, sleep_ticks=1,
        max_tokens=3, max_training_ticks=256, max_seconds=180.)
    assert report["source_restored"] and not report["release_permitted"]
    assert set(report["arms"]) == {"no_replay", "qualified_priority", "balanced", "resilient"}
    assert report["matched_training_receipts_and_ticks"]
    assert report["matched_native_trainable_weights"]
    assert report["status"] in ("INCONCLUSIVE_NO_NATURAL_WAKE",
                                "INCONCLUSIVE_NO_SCORED_PRESSURE", "INCONCLUSIVE_NO_QUEUE_PRESSURE")
    for row in report["arms"].values():
        assert row["physical_ticks"] == 1
        assert row["training_pressure"]["physical_ticks"] > 0
        assert len(row["training_pressure"]["pair_receipts"]) == 2
        assert row["recall"]["protected"]["status"] == "unavailable"
    assert export_native_bundle(tiny)["export_sha256"] == before
    assert "replay_resilience_enabled" not in vars(tiny.life.cfg)
