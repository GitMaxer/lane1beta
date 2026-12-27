"""Wave45: pinned train-only pressure, matched native replay and retention.

No reserve labels influence selection; caller chooses the ordered train keys
before the experiment. No candidate or master state is ever published.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from collections import Counter

from tools.probes.causal_context_atlas import _digest, _require, _sha
from ziwago.cognition.language import trace_corpus as tc
from ziwago.scco.replay_resilience import queue_coverage
from ziwago.scco.replay_balance import event_identity


@dataclass(frozen=True)
class PressurePair:
    key: str
    family_id: str
    prompt: str
    response: str
    prompt_ids: tuple[int, ...]
    answer_ids: tuple[int, ...]

    @property
    def event_id(self):
        return "wave45/" + self.key


@dataclass(frozen=True)
class PressurePlan:
    corpus_sha256: str
    tokenizer_sha256: str
    pairs: tuple[PressurePair, ...]

    @property
    def sha256(self):
        return _digest(asdict(self))


def prepare_pressure(corpus, keys, *, expected_corpus_sha256,
                     max_pairs=16, max_positions=128, max_prompt_tokens=64):
    """Select only caller-pinned, unambiguous train records in declared order."""
    _require(type(corpus) is tc.CompiledCorpus and
             0 < len(corpus.records) <= 100_000 and corpus.manifest.get("format") == tc.FORMAT,
             "Bounded compiled corpus required")
    _require(_sha(expected_corpus_sha256) and
             corpus.manifest.get("records_sha256") == expected_corpus_sha256 and
             tc._record_stream_digest(asdict(r) for r in corpus.records) == expected_corpus_sha256
             and _sha(corpus.manifest.get("tokenizer_sha256")), "Corpus digest/tokenizer mismatch")
    corpus.verify_disjoint()
    _require(all(type(n) is int and n > 0 for n in (max_pairs, max_positions, max_prompt_tokens))
             and max_pairs <= 32 and max_positions <= 256 and max_prompt_tokens <= 256,
             "Invalid pressure budget")
    keys = tuple(keys)
    _require(2 <= len(keys) <= max_pairs and len(set(keys)) == len(keys),
             "Declare at least two unique ordered train keys")
    train = {r.key: r for r in corpus.shard("train")}
    _require(all(k in train for k in keys), "Pressure must use only train records")
    records = [train[k] for k in keys]
    _require(all(r.teacher.acceptable_ids == (r.teacher.answer_ids,)
                 and 0 < len(r.raw.prompt_ids) <= max_prompt_tokens
                 for r in records)
             and sum(r.scored_positions for r in records) <= max_positions,
             "Ambiguous or oversized train pressure")
    pairs = tuple(PressurePair(r.key, r.component_id, r.raw.prompt, r.response,
                               r.raw.prompt_ids, r.teacher.answer_ids) for r in records)
    return PressurePlan(expected_corpus_sha256, corpus.manifest["tokenizer_sha256"], pairs)


def prepare_native_pairs(core, plan, panel_prompt_ids, panel_families):
    """Called under read-only rollback, before any arm: no target in stimulus."""
    from ziwago.app.data import TokenizedDialogPair
    from ziwago.cognition.language.event_address import _sites
    _require(type(plan) is PressurePlan and plan.tokenizer_sha256 == core.tokenizer_sha256,
             "Native pressure tokenizer mismatch")
    registered = core.spiking_language_loop.token_to_col
    eos = core.eos_token_id
    vocabulary = getattr(core, "_id_to_token_raw", None)
    _require(isinstance(vocabulary, dict) and eos in vocabulary,
             "Native pressure requires loaded tokenizer vocabulary")
    native = []
    for p in plan.pairs:
        _require(tuple(core.encode_text(p.prompt)) == p.prompt_ids and
                 tuple(core.encode_text(p.response)) == p.answer_ids and
                 p.prompt_ids not in panel_prompt_ids and p.family_id not in panel_families,
                 "Pressure encodings or exact protected panel boundary mismatch")
        _require(all(t in vocabulary for t in (*p.prompt_ids, *p.answer_ids)),
                 "Pressure IDs must belong to loaded native vocabulary")
        _require(0 < len(p.answer_ids) < core.dendritic_plateau_readout.max_pos and
                 eos not in p.answer_ids and all(t in registered for t in p.answer_ids),
                 "Pressure target must be registered with EOS room")
        native.append(TokenizedDialogPair(
            source_dataset="wave45/" + p.key, stimulus_ids=list(p.prompt_ids),
            response_ids=list(p.answer_ids), split="train",
            event_address={"event_id": p.event_id, "window_offset": 0,
                           "cue_sites": _sites(p.prompt)}))
    return tuple(native)


def run_native_pressure(core, plan, pairs, capacity, max_ticks, check_time, *, wave_offset=0):
    """Actual native spiking + hippocampal learning; no generated losses."""
    from copy import deepcopy
    _require(type(wave_offset) is int and wave_offset >= 0, "Invalid pressure wave offset")
    life, chem = core.life, core.chemistry
    before_queue = queue_coverage(life.replay)
    before_evictions, before_replay = life.replay_evictions, life.replay_events
    before_phase_rows, start = len(chem.phase_events), int(chem.tick)
    before_admission = deepcopy(getattr(life, "_replay_resilience_admission", {}))
    receipts = []
    reasons = Counter()
    for i, pair in enumerate(pairs):
        check_time()
        out = core.train_wave_with_neuromodulator_reward(
            [deepcopy(pair)], wave_idx=wave_offset+i+1, training_modules=("spiking", "hippocampus"))
        rows = out["pair_training_statuses"]
        _require(len(rows) == 1, "Missing native training pair receipt")
        row = rows[0]
        receipts.append({"key": plan.pairs[i].key,
                         "training_status": row["training_status"],
                         "module_updates": row["module_updates"],
                         "token_credit_receipts": row["token_credit_receipts"],
                         "reason": row.get("reason")})
        reasons.update(r["loss_status"] for r in row["token_credit_receipts"])
        _require(0 <= int(chem.tick)-start <= max_ticks, "Training tick budget exceeded")
        _require(chem.is_awake and life.replay_events == before_replay and
                 all(p.get("to") == "awake" for p in chem.phase_events[before_phase_rows:]),
                 "Pressure left awake phase or replayed; matched experiment refused")
    actual = [r for pair in receipts for r in pair["token_credit_receipts"]]
    scored = [r for r in actual if r["loss_status"] == "scored"]
    scored_ids = {event_identity({"learning_receipt": r}) for r in scored}
    _require(None not in scored_ids and scored_ids <= {p.event_id for p in plan.pairs},
             "Native scored credit lacks matched pressure event")
    queued_ids = {event_identity(item) for item in life.replay} - {None}
    after_admission = getattr(life, "_replay_resilience_admission", {})
    rejected = after_admission.get("rejected", 0) - before_admission.get("rejected", 0)
    evicted = life.replay_evictions - before_evictions
    # Compare exact hashes of the existing native trainable owner inventory.
    # No extra weight copies, writes, or synthetic training receipts.
    from ziwago.organism.native_slot_bundle import _inventory, _quiescent
    from ziwago.organism.trainer_handoff import data_sha256
    _quiescent(core)
    owners, _, _, _, _ = _inventory(core)
    weights_sha = data_sha256(owners)
    check_time()
    allocation = {}
    if life.cfg.replay_allocation_enabled:
        from ziwago.scco.replay_allocation import awake_epoch, allocation_coverage
        allocation = {"allocation": allocation_coverage(life.replay, awake_epoch(chem.phase_events)),
                      "last_allocation_admission": deepcopy(after_admission.get("last", {}).get("allocation", {})),
                      "allocation_reservations": (after_admission.get("allocation_reservations", 0)
                                                  - before_admission.get("allocation_reservations", 0))}
    return {**allocation, "native_trainable_weights_sha256": weights_sha, "plan_sha256": plan.sha256, "physical_ticks": int(chem.tick)-start,
            "receipt_sha256": _digest(receipts), "pair_receipts": receipts,
            "loss_status_counts": dict(reasons), "scored_records": len(scored),
            "scored_events": len(scored_ids), "retained_pressure_events": len(scored_ids & queued_ids),
            "queue_before": before_queue, "queue_after": queue_coverage(life.replay),
            "capacity": capacity, "evicted_existing": evicted, "rejected_incoming": rejected,
            "overflow_observed": evicted > 0 or rejected > 0}


def run_resilience_experiment(core, corpus, keys, panel, *,
                              expected_corpus_sha256, expected_panel_sha256,
                              anchor_path, anchor_receipt, disposable=False,
                              capacity=8, max_training_ticks=4096,
                              sleep_ticks=4096, max_seconds=1200., **limits):
    """Four matched native training/sleep arms then independent free recall.

    The small capacity is an explicitly controlled pressure intervention in
    ALL branches. A training/wake gap yields no positive result. Call on an
    exclusive disposable checkpoint with external hard resource limits.
    """
    from tools.probes.memory_consolidation import run_experiment
    _require(disposable is True, "Explicit disposable recipient required")
    _require(type(capacity) is int and 1 <= capacity <= 128 and
             type(max_training_ticks) is int and 1 <= max_training_ticks <= 8192,
             "Invalid capacity or training tick budget")
    plan = prepare_pressure(corpus, keys, expected_corpus_sha256=expected_corpus_sha256)
    return run_experiment(
        core, panel, expected_panel_sha256=expected_panel_sha256,
        anchor_path=anchor_path, anchor_receipt=anchor_receipt, disposable=True,
        sleep_ticks=sleep_ticks, max_seconds=max_seconds, compare_resilience=True,
        _pressure_plan=plan, _pressure_capacity=capacity,
        _max_training_ticks=max_training_ticks, **limits)
