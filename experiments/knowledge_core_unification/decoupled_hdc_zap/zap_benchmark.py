"""Reproducible route/HKB isolation panel; NumPy only, no physical ticks.

Run from repository root:
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m \
    experiments.knowledge_core_unification.decoupled_hdc_zap.zap_benchmark

Independent seeded worlds each have incompatible values for the same key in
four zones. A cue observation precedes a noisy, partly uninformative query.
Two learned policies use exactly the same features/parameter dimensions, labels,
training observations, page widths, and two-zone read cap. The context-only
control zeros history slots. Shuffled history and oracle/seeded random controls
have the same read cap; they are labeled diagnostic controls, not native arms.
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
import time

import numpy as np

from .geometry import Knowledge, GeometryComposer, Layout
from .zap import ZoneActivationPattern, Chemistry, LearningEvidence, fixed_activation
from .hkb import HypothesisBank, AcquisitionEvidence


SEEDS = tuple(range(1101, 1109))
ZONES = 4
CONTEXT_DIM = 8
KEYS = 8
FIT_EPISODES = 128
HELD_EPISODES = 40
D = 256
MAX_ACTIVE = 2


def _key(rng):
    return Knowledge.from_vector(rng.standard_normal(64).astype(np.float32))


def _normalize(a):
    a = np.asarray(a, dtype=np.float32)
    return a / max(float(np.linalg.norm(a)), 1e-12)


def _cue(rng, prototypes, zone):
    return _normalize(prototypes[zone] + .20 * rng.standard_normal(CONTEXT_DIM))


def _query_context(rng, prototypes, zone):
    return _normalize(.20 * prototypes[zone] + .55 * rng.standard_normal(CONTEXT_DIM))


def _payload(rng):
    return rng.choice(np.array([-1., 1.], dtype=np.float32), D)


def _metrics():
    return dict(cases=0, route_top1=0, route_coverage=0, recall_top1=0,
                recall_top2=0, zone_reads=0, records_scored=0, array_bytes_read=0,
                operator_calls=0, fft_forward_calls=0, fft_inverse_calls=0)


def _count(metrics, route, recall, target, key_index):
    correct_id = f"{target}:{key_index}"
    metrics["cases"] += 1
    metrics["route_top1"] += int(bool(route.active_zones) and route.active_zones[0] == target)
    metrics["route_coverage"] += int(target in route.active_zones)
    metrics["recall_top1"] += int(len(recall) > 0 and recall[0].hypothesis_id == correct_id)
    metrics["recall_top2"] += int(any(r.hypothesis_id == correct_id for r in recall))
    metrics["zone_reads"] += len(recall.zones_read)
    metrics["records_scored"] += recall.records_scored
    metrics["array_bytes_read"] += recall.array_bytes_read
    metrics["operator_calls"] += recall.operator_calls
    metrics["fft_forward_calls"] += recall.fft_forward_calls
    metrics["fft_inverse_calls"] += recall.fft_inverse_calls


def run_world(seed):
    start = time.perf_counter()
    # Independent RNG streams: held observations never enter controller fit.
    geom = np.random.default_rng(seed)
    train = np.random.default_rng(seed + 100_000)
    held = np.random.default_rng(seed + 200_000)
    write = np.random.default_rng(seed + 300_000)
    proto = np.linalg.qr(geom.standard_normal((CONTEXT_DIM, ZONES)))[0].T.astype(np.float32)
    keys = [_key(geom) for _ in range(KEYS)]
    payloads = [[_payload(geom) for _ in keys] for _ in range(ZONES)]
    recurrent = ZoneActivationPattern(ZONES, 64, CONTEXT_DIM, MAX_ACTIVE, seed, recurrent=True)
    no_history = ZoneActivationPattern(ZONES, 64, CONTEXT_DIM, MAX_ACTIVE, seed, recurrent=False)
    direct = HypothesisBank(ZONES, KEYS + 1, D, activation_policy=recurrent)
    composer = GeometryComposer(Layout(), width=D, direct_width=D // 2, seed=seed)
    hybrid = HypothesisBank(ZONES, KEYS + 1, D, composer=composer)
    for z in range(ZONES):
        for i, h in enumerate(keys):
            assert direct.seed(z, h, payloads[z][i], f"{z}:{i}")
            assert hybrid.seed(z, h, payloads[z][i], f"{z}:{i}")
    assert direct.payload_bytes == hybrid.payload_bytes
    assert direct.digest == hybrid.digest
    fit_feedback = 0
    for target in train.permutation(np.tile(np.arange(ZONES), FIT_EPISODES // ZONES)):
        target = int(target)
        cue_h, query_h = _key(train), _key(train)
        cue_c = _cue(train, proto, target)
        query_c = _query_context(train, proto, target)
        for policy in (recurrent, no_history):
            state = policy.initial_state()
            for h, c in ((cue_h, cue_c), (query_h, query_c)):
                receipt, state = policy.step(h, c, Chemistry(), state)
                # Synthetic supervised observation arrives *after* the route.
                assert policy.learn(receipt, target, LearningEvidence(receipt.event_id))
                fit_feedback += 1
    fit_s = time.perf_counter() - start
    versions = [recurrent.parameter_version, no_history.parameter_version]
    methods = ("recurrent_direct", "context_only_direct", "shuffled_history_direct",
               "random_direct", "oracle_direct", "recurrent_hybrid")
    rows = {condition: {m: _metrics() for m in methods} for condition in ("clean", "noisy")}
    field_identity_checks = 0
    eval_steps = 0
    last_state_bytes = 0
    for target in held.permutation(np.tile(np.arange(ZONES), HELD_EPISODES // ZONES)):
        target = int(target)
        idx = int(held.integers(KEYS))
        clue_h = _key(held)
        c = _cue(held, proto, target)
        qctx = _query_context(held, proto, target)
        wrong = (target + 1 + int(held.integers(ZONES - 1))) % ZONES
        wrong_c = _cue(held, proto, wrong)
        distractor = (target + 1) % ZONES
        random_z = tuple(int(z) for z in held.choice(ZONES, MAX_ACTIVE, replace=False))
        for condition, h in (("clean", keys[idx]), ("noisy", Knowledge.from_vector(
                _normalize(keys[idx].vector) + .11 * held.standard_normal(64).astype(np.float32)))):
            identity = h.identity
            receipts = {}
            for name, policy, context in (
                    ("recurrent_direct", recurrent, c),
                    ("context_only_direct", no_history, c),
                    ("shuffled_history_direct", recurrent, wrong_c)):
                clue, state = policy.step(clue_h, context, Chemistry(), policy.initial_state(), remember=False)
                route, state2 = policy.step(h, qctx, Chemistry(), state, remember=False)
                eval_steps += 2
                assert route.previous_event == clue.event_id
                assert route.knowledge_identity == identity == h.identity
                field_identity_checks += 1
                last_state_bytes = state2.nbytes
                receipts[name] = route
            receipts["random_direct"] = fixed_activation(ZONES, random_z)
            w = np.zeros(ZONES, np.float32)
            w[target], w[distractor] = .75, .25
            receipts["oracle_direct"] = fixed_activation(ZONES, (target, distractor), w)
            receipts["recurrent_hybrid"] = receipts["recurrent_direct"]
            for method in methods:
                bank = hybrid if method == "recurrent_hybrid" else direct
                route = receipts[method]
                recall = bank.recall(h, route, limit=2)
                assert len(recall.zones_read) == MAX_ACTIVE
                _count(rows[condition][method], route, recall, target, idx)
    assert versions == [recurrent.parameter_version, no_history.parameter_version]
    assert recurrent.receipt_bytes == no_history.receipt_bytes == 0
    before_bytes = direct.payload_bytes
    old_records = tuple((r.record_id, r.payload.tobytes(), r.knowledge.identity) for r in direct.records)
    old_digest = direct.digest
    acquire_attempted = acquire_accepted = reject_unselected = gate_denials = 0
    new_records = []
    for z in range(ZONES):
        h = _key(write)
        p = _payload(write)
        _, s = recurrent.step(_key(write), _cue(write, proto, z), Chemistry(),
                              recurrent.initial_state(), remember=False)
        route, _ = recurrent.step(h, _query_context(write, proto, z), Chemistry(), s)
        acquire_attempted += 1
        e = AcquisitionEvidence(route.event_id, z)
        rejected = direct.acquire(z, h, p, f"new:{z}", AcquisitionEvidence(
            route.event_id, z, confidence=0.1), route)
        assert not rejected
        assert rejected.digest_before == rejected.digest_after
        gate_denials += 1
        result = direct.acquire(z, h, p, f"new:{z}", e, route)
        if result:
            acquire_accepted += 1
            new_records.append((z, h, f"new:{z}"))
        else:
            assert z not in route.active_zones
            reject_unselected += 1
    verify_before = {r.record_id: (r.payload.tobytes(), r.knowledge.identity) for r in direct.records}
    retained = sum(verify_before.get(rid) == (p, identity) for rid, p, identity in old_records)
    old_top1 = new_top1 = 0
    for z in range(ZONES):
        for i, h in enumerate(keys):
            r = direct.recall(h, fixed_activation(ZONES, (z,)), limit=1)
            old_top1 += int(r[0].hypothesis_id == f"{z}:{i}")
    for z, h, name in new_records:
        r = direct.recall(h, fixed_activation(ZONES, (z,)), limit=1)
        new_top1 += int(r[0].hypothesis_id == name)
    # After separating chemistry from h, identical input can yield 2/1/0 reads.
    counts = []
    h = keys[0]
    for energy in (1, .6, 0):
        route, _ = recurrent.step(h, np.zeros(CONTEXT_DIM), Chemistry(energy=energy),
                                  recurrent.initial_state(), remember=False)
        rr = direct.recall(h, route, limit=2)
        assert route.knowledge_identity == h.identity
        counts.append([energy, route.budget, len(rr.zones_read), rr.records_scored])
    return dict(seed=seed, routes=rows, synthetic_fit_feedback=fit_feedback,
                synthetic_eval_policy_steps=eval_steps,
                field_identity_checks=field_identity_checks, fit_seconds=fit_s,
                elapsed_seconds=time.perf_counter()-start,
                router_parameter_bytes=recurrent.parameter_bytes,
                controller_state_bytes=last_state_bytes,
                current_receipt_bytes_after_acquisition=recurrent.receipt_bytes,
                composed_operator_parameter_bytes=composer.parameter_nbytes,
                bank_stored_array_bytes_before=before_bytes,
                bank_stored_array_bytes_after=direct.payload_bytes,
                bank_key_bytes_after=direct.key_bytes,
                bank_value_bytes_after=direct.value_bytes,
                old_bank_digest=old_digest, new_bank_digest=direct.digest,
                acquisition=dict(attempts=acquire_attempted, accepted=acquire_accepted,
                                 unselected_denied=reject_unselected,
                                 low_confidence_denied=gate_denials,
                                 old_records=len(old_records), retained_exact=retained,
                                 old_oracle_top1=old_top1, new_oracle_top1=new_top1),
                chemistry_budget_read_counts=counts)


def run():
    worlds = [run_world(seed) for seed in SEEDS]
    aggregate = {}
    for cond in worlds[0]["routes"]:
        aggregate[cond] = {}
        for method in worlds[0]["routes"][cond]:
            metric_names = worlds[0]["routes"][cond][method]
            aggregate[cond][method] = {
                k: sum(w["routes"][cond][method][k] for w in worlds)
                for k in metric_names}
    return dict(
        schema="decoupled_zap_hkb_panel_v1",
        qualification="synthetic NumPy / no native ticks, no EOS, no free generation",
        seeds=list(SEEDS),
        design=dict(zones=ZONES, keys_per_zone=KEYS,
                    payload_fp32_width=D, stored_key_fp32_width=64,
                    fit_episodes_per_policy_per_world=FIT_EPISODES,
                    held_episodes_per_condition_per_world=HELD_EPISODES, max_active=MAX_ACTIVE),
        caveats=[
            "Each world trains from observations in that world's synthetic cue alphabet; held symbols/noise are independent, not natural-language transfer.",
            "Context-only zeros recurrent slots with identical parameter count and fit labels; shuffled-history is an actual wrong cue, not post hoc label leak.",
            "Oracle has known true zone and useful unequal weights; random uses identical zone budget but uniform weights. They are diagnostic controls.",
            "Full-record HKB stores h plus payload, not a native compressed superposed page; stored array bytes exclude Python metadata, temporary CPU arrays and process RSS.",
            "Hybrid operator is transient and uses same underlying bank payload bytes but extra operator parameters/FFT work; not a matched-total-memory claim.",
            "array_bytes_read counts unique touched canonical active fields and output payload bytes per recall, not repeated accesses, temporary arrays, bandwidth or RSS.",
            "Acquisition evidence flags are caller-owned synthetic observations; old/new oracle recall isolates retention from routing and is not native skill learning.",
        ],
        physical_ticks=0,
        aggregate=aggregate,
        acquisition_totals={k: sum(w["acquisition"][k] for w in worlds)
                            for k in worlds[0]["acquisition"]},
        field_identity_checks=sum(w["field_identity_checks"] for w in worlds),
        recurrent_direct_noisy_seed_wins_over_context_only=sum(
            w["routes"]["noisy"]["recurrent_direct"]["recall_top1"] >
            w["routes"]["noisy"]["context_only_direct"]["recall_top1"] for w in worlds),
        mean_elapsed_seconds=mean(w["elapsed_seconds"] for w in worlds),
        worlds=worlds
    )


if __name__ == "__main__":
    p = Path(__file__).with_name("zap_summary.json")
    result = run()
    p.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "worlds"}, indent=2, sort_keys=True))
