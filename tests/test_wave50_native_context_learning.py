"""Wave50 actual small Flat, synthetic codec; no checkpoint-quality claim."""
import json
import os
import re
from pathlib import Path

import pytest

from test_trace_first_trainer import tiny
from test_wave45_native_memory_resilience import isolate_fixture_rng
from test_wave46_native_memory_homeostasis import _tiny_anchor
from test_wave48_native_memory_allocation import _pressure
from tools.probes.context_learning import run_context_learning, ARMS
from tools.probes.memory_consolidation import RetentionCase, panel_sha256
from tools.probes.causal_context_atlas import _digest
from tools.prepare_trace_corpus import synthetic_rows
from ziwago.cognition.language import trace_corpus as tc
from ziwago.organism.native_slot_bundle import export_native_bundle
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.organism.token_balance import current_training_scope


def _write(tmp_path, name, report, summary):
    directory = Path(os.environ.get("WAVE50_REPORT_DIR", str(tmp_path)))
    directory.mkdir(parents=True, exist_ok=True)
    (directory / (name + ".json")).write_text(json.dumps(report, ensure_ascii=False,
            indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("WAVE50_" + name.upper() + " " + json.dumps(summary, ensure_ascii=False, allow_nan=False))


def _reversible_fixture(tiny, tmp_path):
    # Reuse the same native neurons/synthetic VSA as previous waves, but
    # not their lossy hash test codec: training decodes token IDs to text
    # for clause addressing, so an input round-trip must preserve tokens.
    _tiny_anchor(tiny, tmp_path, short_phases=True, engineered_threshold=False)
    rows = list(synthetic_rows(4))
    protected = (RetentionCase("a", "protected-a", "What neurons", ("integrate",)),
                 RetentionCase("b", "protected-b", "What water", ("flows",)))
    pattern = re.compile(r"\n|\w+|[^\w\s]")
    terms = {"\n"}
    for i, row in enumerate(rows):
        row["split"] = ("train", "train", "dev", "reserve")[i//4]
        for k in ("text", "query", "response", "foil"):
            terms.update(pattern.findall(row[k]))
    for case in protected:
        for t in (case.prompt, *case.accepted_responses):
            terms.update(pattern.findall(t))
    assert len(terms) <= 31
    order = sorted(terms)
    order.extend(f"fixture{i}" for i in range(len(order),31))
    index = {t: i for i,t in enumerate(order)}
    tiny._id_to_token_raw = {i: (t if t in (".","?","\n") else " "+t)
                             for i,t in enumerate(order)}
    tiny._id_to_token_raw[31] = "<|endoftext|>"
    tiny._decoded_token_cache = {}
    tiny.encode_text = lambda text: [index[t] for t in pattern.findall(text)]
    tiny.tokenizer_sha256 = _digest({"version": "wave50-reversible-word-punct-v1",
                                    "raw": tiny._id_to_token_raw})
    corpus = tc.compile_records(rows, tiny.encode_text, tokenizer_sha256=tiny.tokenizer_sha256)
    # Choose the first pinned genuine contrasting question pair from the
    # same scene wording. Neither response nor its ID enters free generation.
    a,b = next((a,b) for a,b in corpus.contrast_pairs("train") if a.text == b.text)
    return corpus, (a.key,b.key), protected


def test_native_context_and_error_balance_factorial(tiny, tmp_path):
    corpus, keys, protected = _reversible_fixture(tiny, tmp_path)
    # tiny_core uses __new__ rather than Flat.__init__. Once dendritic
    # tokens exist, TDR really calls neuromodulatory_gains, which requires
    # the constructor's frozen initial operating point. Capture it once
    # from the actual fixture chemistry BEFORE either anchor, not per arm.
    tiny._neuromod_reference = dict(tiny._raw_neuromod_gains())
    path = tmp_path / "natural-wave50-anchor.pt"
    anchor = save_trace_anchor(tiny, path)
    initial = export_native_bundle(tiny)
    theta = [float(c.pyr.theta_base.mean()) for c in tiny.moe_cortex.columns]
    assert all(t != -80. for t in theta)

    def run(path, anchor, **overrides):
        return run_context_learning(tiny, corpus, keys, protected,
            expected_corpus_sha256=corpus.manifest["records_sha256"],
            expected_panel_sha256=panel_sha256(protected), anchor_path=path,
            anchor_receipt=anchor, disposable=True, max_tokens=4,
            max_seconds=300., **overrides)

    # Real unmodified threshold base versus explicitly saturated control.
    # Both use the same deterministic firing setting, initial native weights,
    # train events, opportunity count, and non-target-driven extra dwell.
    reports = {}
    weight_hash = None
    for label in ("natural_threshold", "engineered_minus80"):
        if label == "engineered_minus80":
            for col in tiny.moe_cortex.columns:
                col.pyr.theta.fill_(-80.)
                col.pyr.theta_base.fill_(-80.)
            path = tmp_path / "engineered-wave50-anchor.pt"
            anchor = save_trace_anchor(tiny, path)
        before = export_native_bundle(tiny)
        report = run(path, anchor)
        assert current_training_scope(tiny) is None
        assert export_native_bundle(tiny)["export_sha256"] == before["export_sha256"]
        assert report["source_restored"] and not report["release_permitted"]
        assert set(report["arms"]) == set(ARMS)
        w = {r["initial_weights_sha256"] for r in report["arms"].values()}
        assert len(w) == 1
        if weight_hash is None:
            weight_hash = next(iter(w))
        else:
            assert w == {weight_hash}
        for row in report["arms"].values():
            assert row["credit"]["content"]["planned"] == 12
            assert row["credit"]["eos"]["planned"] == 4
            assert row["discrimination"]["train_cases"] == 2
            assert len(row["recall"]) == 4 and len(row["presentations"]) == 4
            for key, r in row["credit"].items():
                assert r["planned"] == r["scored"]+r["eventless"]+r["not_updated"]+r["unpresented"]
                if r["scored"] == 0:
                    assert r["mean_native_nll"] is None
                if not row["balance_enabled"]:
                    assert r["damped_scored"] == 0
            for r in row["recall"].values():
                assert r["selected_ticks"] <= r["executed_ticks"]
                if r["first"] and r["first"]["eventful"]:
                    assert r["first"]["fingerprints"]["raw_mesh_scores_sha256"]
                    assert r["first"]["activity"]["valid_zone_rows"] > 0
        report["theta_base_means"] = [float(c.pyr.theta_base.mean()) for c in tiny.moe_cortex.columns]
        reports[label] = report
        if label == "natural_threshold":
            with pytest.raises(TimeoutError, match="training tick budget"):
                run(path, anchor, max_train_ticks=1)
            assert export_native_bundle(tiny)["export_sha256"] == before["export_sha256"]
            assert current_training_scope(tiny) is None
    assert initial["weights"].keys() == before["weights"].keys()
    def compact(report):
        return {arm: {"ticks": r["physical_training_ticks"], "credit": r["credit"],
                      "discrimination": r["discrimination"],
                      "module_updates": {k: sum(p["module_updates"].get(k, 0) for p in r["presentations"])
                                         for k in r["modules"]},
                      "first_sources": {k: {s: v["state"] for s, v in p["first"]["sources"].items()}
                                        if p["first"] else None for k, p in r["recall"].items()},
                      "free_text": {k:p["response"] for k,p in r["recall"].items()}}
                for arm, r in report["arms"].items()}
    _write(tmp_path, "context", {"fixture": "tiny_native_same_weights_reversible_synthetic_codec",
          "initial_native_weights_equal": True, "threshold_modes": reports,
          "release_permitted": False}, {k: compact(r) for k,r in reports.items()})


def test_native_distinct_event_capacity_pressure(tmp_path):
    rows = {}
    for cap in (4, 8, 16, 32):
        for label, old, fresh in (("old_dominant", 100., 1.), ("new_dominant", 1., 100.)):
            b = _pressure(5010, False, old, fresh, capacity=cap)
            a = _pressure(5010, True, old, fresh, capacity=cap)
            assert b["phase_ticks"] == a["phase_ticks"]
            assert b["physical_ticks"] == a["physical_ticks"] == 2*cap+8
            assert b["weight_sha256"] == a["weight_sha256"]
            for row in (b, a):
                assert row["max_queue"] == len(row["survivors"]) == cap
                assert row["fresh_admission_attempts"] == cap
                assert row["old_presented"] == row["fresh_presented"] == cap
            assert b["fresh_count"] == (0 if label == "old_dominant" else cap)
            assert a["coverage"]["fresh_events"] == a["fresh_count"]
            assert a["coverage"]["fresh_events"]+a["coverage"]["carried_events"] == cap
            assert 0 < a["fresh_count"] < cap
            assert a["admission"]["allocation_reservations"] == cap
            rows[f"{cap}-{label}"] = {"homeostatic": b, "allocated": a}
    _write(tmp_path, "capacity", {"fixture": "reduced_native_addressed_synthetic_credit_matched_clock_veto",
          "pairs": rows, "release_permitted": False},
          {k: {a: {"fresh": r["fresh_count"], "carried": r["capacity"]-r["fresh_count"],
                   "reservations": r["admission"].get("allocation_reservations", 0), "ticks": r["physical_ticks"]}
               for a,r in v.items()} for k,v in rows.items()})
