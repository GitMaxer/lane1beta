"""HKB-04, CPU only. Single BLAS thread. Numbers are from controlled worlds."""

from __future__ import annotations

import json
import platform
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .benchmark import _size
from .body import KnowledgeBody
from .bound_world import (
    HOME,
    PATHS,
    SEEDS,
    calibration,
    read_packet,
    record,
    report,
    target,
    world,
)
from .contract import INDEX, Query
from .joint import factual
from .readplan import ReadPlan
from .superposition import Memory, address, basis, values
from .trajectory import freeze, trajectory_current, travel

ERROR = 1e-8
FIRST = "held-0"
AB = PATHS[0]


def vec(state):
    x = np.zeros((64, 3))
    for k, p in state.items():
        x[k] = p
    return x.ravel()


def feature(field):
    return vec({i: p for i, _, p in field.rows})


def result(read):
    return (
        vec({INDEX[label]: p for label, p in read.inferred}) if read.inferred else None
    )


def tick():
    return perf_counter_ns()


def timing(series):
    return {
        "n": len(series),
        "median_us": float(np.median(series) / 1000),
        "p95_us": float(np.percentile(series, 95) / 1000),
    }


def score(counter, truth, guess):
    if guess is None:
        counter["refused"] += 1
    elif np.max(np.abs(truth - guess)) <= ERROR:
        counter["correct"] += 1
    else:
        counter["wrong"] += 1


def flat(x, path, program):
    laws = {law.name: law for law in program.laws}
    for op in path:
        law = laws[op]
        out = np.zeros_like(x)
        out[list(law.destination)] = x[list(law.source)]
        x = out
    return x


def tables(training):
    # Information-matched examples. The nearest-example bank is deliberately
    # allowed extra space. The exact flat operator uses the identical learned law.
    return {
        op: tuple(
            np.stack(col)
            for col in zip(
                *[
                    (vec(a), vec(b))
                    for part, p, a, b in training
                    if part == "fit" and p == op
                ],
                strict=True,
            )
        )
        for op in ("a", "b")
    }


def nearest(x, path, bank):
    for op in path:
        a, b = bank[op]
        score = (a @ x) / np.linalg.norm(a, axis=1)
        hits = np.flatnonzero(score.max() - score <= 1e-10)
        if len(hits) != 1:
            return None
        x = b[hits[0]]
    return x


def _simplex(row):
    sorted_row = np.sort(row)[::-1]
    threshold = (np.cumsum(sorted_row) - 1.0) / np.arange(1, 4)
    return np.maximum(row - threshold[np.flatnonzero(sorted_row > threshold)[-1]], 0.0)


def direct(memory):
    """Ordinary unbinding followed by projection, without cancellation."""
    out = {}
    for page in memory.pages:
        for slot in page.slots:
            x = (slot.columns(memory.width, memory.seed).T @ page.vector).reshape(-1, 4)
            out[slot.key] = vec(
                {i: _simplex(p[:3]) for i, p in zip(slot.indices(), x, strict=True)}
            )
    return out


def _cost(memory, program, bank):
    # All comparisons charge an identical directory, generation and law budget.
    allocation = memory.allocation()
    seen = set()
    owner = memory.owner
    body_size = _size(owner, seen)
    memory_size = _size(memory, seen)
    train_size = _size(program.calibration, seen)
    program_size = _size(program, seen)
    return allocation | {
        "operator_and_seal": len(program.packed()) + len(program.digest) + 8,
        "flat_payload": sum(
            s.mask.bit_count() * 4 * 8 for p in memory.pages for s in p.slots
        ),
        "nearest_exemplar_bytes": sum(x.nbytes for pair in bank.values() for x in pair),
        "shared_basis": basis(memory.width).nbytes,
        "max_design": max(p.design(memory.seed).nbytes for p in memory.pages),
        "journal": len(owner.dumps()),
        "cold": len(owner.snapshot()),
        "training_journal": len(program.calibration.dumps()),
        "python_owner": body_size,
        "python_memory_extra": memory_size,
        "python_training": train_size,
        "python_program_extra": program_size,
    }


def _flat_values(memory, world):
    # Same slots and proof metadata, pad payload up to the exact M byte budget.
    packed = {}
    used = 0
    for page in memory.pages:
        for slot in page.slots:
            f = factual(world.body, Query.parse(world.queries[slot.key[5]])).paired
            packed[slot.key] = (slot, values(f).astype("<f8").tobytes())
            used += len(packed[slot.key][1])
    return packed, bytes(sum(len(p.signal) for p in memory.pages) - used)


def _flat_read(program, w, wire, path, store):
    q = Query.parse(wire)
    record = factual(w.body, q)
    assert record.evidence.status == "observed" and program.current()
    slot, data = store[address(q)]
    p = np.frombuffer(data, "<f8").reshape(-1, 4)
    x = vec({i: r[:3] for i, r in zip(slot.indices(), p, strict=True)})
    return flat(x, path, program)


def panel(seed, width, program, maps, training):
    w = world(seed)
    t = tick()
    m = Memory.acquire(w.body, ("sense",), width=width, seed=seed)
    build = tick() - t
    store, padding = _flat_values(m, w)
    bank = tables(training)
    direct_reads = direct(m)
    stats = defaultdict(Counter)
    setup_times, hot_times, plan_sizes = [], [], []
    path_examples = {(op,): v for op, v in bank.items()}
    failed_bindings = {}
    for page in m.pages:
        failed_bindings.update(page.unbind(seed + 1) or {})
    timing_h, timing_flat = [], []
    max_error = max_raw = 0.0
    prefix = Counter()
    inverse = Counter()
    held_order = 0
    zapped = 0
    wrong_seed = 0
    for page in m.pages:
        wrong_seed += int(page.unbind(seed + 1) is None)
        zapped += int(
            type(page)(page.slots, bytes(len(page.signal))).unbind(seed) is None
        )
    for who, wire in w.queries.items():
        x = vec(w.states[who])
        key = address(Query.parse(wire))
        t = tick()
        plan = ReadPlan.compile(m, key)
        setup_times.append(tick() - t)
        plan_sizes.append(plan.nbytes())
        raw = direct_reads[key]
        max_raw = max(max_raw, float(np.max(abs(raw - x))))
        assert m.recover(key)[0] == "recovered"
        for path in PATHS:
            truth = vec(target(w.states[who], path, maps))
            start = tick()
            read = travel(m, program, wire, path)
            timing_h.append(tick() - start)
            y = result(read)
            start = tick()
            hot = travel(m, program, wire, path, plan=plan)
            hot_times.append(tick() - start)
            assert result(hot) is not None
            np.testing.assert_allclose(result(hot), y, atol=ERROR, rtol=0.0)
            score(stats["layout_plan"], truth, result(hot))
            start = tick()
            baseline = _flat_read(program, w, wire, path, store)
            timing_flat.append(tick() - start)
            assert y is not None
            max_error = max(max_error, float(np.max(abs(truth - y))))
            rev = path[::-1]
            held_order += int(
                np.max(abs(vec(target(w.states[who], rev, maps)) - truth)) > ERROR
            )
            for k, output in {
                "bound": y,
                "flat_same_bytes": baseline,
                # No complete path was present in the training set.
                "whole_path_table": None
                if path not in path_examples
                else nearest(x, path, bank),
                "cosine": nearest(x, path, bank),
                "marginal": bank[path[-1]][1].mean(axis=0),
                "raw_unbinding": flat(raw, path, program),
                "reverse_order": result(travel(m, program, wire, rev, plan=plan)),
                "wrong_binding": None
                if key not in failed_bindings
                else flat(feature(failed_bindings[key]), path, program),
            }.items():
                score(stats[k], truth, output)
            for j in range(1, len(path)):
                expected = vec(target(w.states[who], path[:j], maps))
                score(
                    prefix,
                    expected,
                    result(travel(m, program, wire, path[:j], plan=plan)),
                )
            undo = travel(m, program, wire, path, inverse=True, plan=plan)
            score(inverse, x, flat(result(undo), path, program))
    return {
        "seed": seed,
        "width": width,
        "theta": program.digest,
        "M": m.generation,
        "known_single_transition_validation": sum(
            law.validation for law in program.laws
        ),
        "operators": [[law.name, law.train, law.validation] for law in program.laws],
        "scores": dict(stats),
        "interior": prefix,
        "inverse_round_trip": inverse,
        "order_changes_truth": held_order,
        "max_error": max_error,
        "max_raw_error": max_raw,
        "wrong_binding_pages_refused": wrong_seed,
        "zero_pages_refused": zapped,
        "flat_padding": len(padding),
        "storage": _cost(m, program, bank),
        "travel": timing(timing_h),
        "flat_read": timing(timing_flat),
        "plan_setup": timing(setup_times),
        "plan_read": timing(hot_times),
        "all_plans_bytes": sum(plan_sizes),
        "max_single_plan": max(plan_sizes),
        "build_us": build / 1000,
    }


def _rotate(state, amount):
    return {i: tuple(np.roll(p, amount).tolist()) for i, p in state.items()}


def _signature(memory):
    return b"".join(p.signal for p in memory.pages)


def cycles(seed, width, program, maps):
    w = world(seed, 11, reserved=tuple(f"new-{i}" for i in range(3)))
    b = w.body
    m = Memory.acquire(b, ("sense",), width=width, seed=seed)
    wire = w.queries[FIRST]
    w_hash = sha256(wire).hexdigest()
    a = w.states[FIRST]
    control = travel(m, program, wire, AB)
    protected = sorted(set(w.states) - {FIRST})
    fixed = program.digest
    counters = defaultdict(Counter)
    probes = []
    times = []
    x = vec(a)
    for cycle in range(3):
        alt = _rotate(a, 1 + cycle % 2)
        start = travel(m, program, wire, AB)
        step = 2 * cycle
        # Identical replay must not create another write or model.
        same = b.write(
            report("obs-" + FIRST, "red", FIRST, a, step), expected_prior=step
        )
        assert same.operation == "replay" and m.refresh() is m
        score(counters["sham"], vec(target(a, AB, maps)), result(start))
        record(b, f"other-{cycle}", FIRST, alt, place=("lab", f"south{cycle}", 7))
        m = m.refresh()
        score(
            counters["wrong_context"],
            vec(target(a, AB, maps)),
            result(travel(m, program, wire, AB)),
        )
        original = m
        plan = ReadPlan.compile(original, address(Query.parse(wire)))
        before_plan = travel(original, program, wire, AB, plan=plan)
        assert before_plan.status == "inferred"
        frozen_reader = sha256(plan.dual).hexdigest()
        # Two independent incoming measurements of a changed content.
        for j, g in enumerate(("red", "blue")):
            t = tick()
            b.write(
                report("obs-" + FIRST, g, FIRST, alt, step + 1), expected_prior=step
            )
            assert travel(m, program, wire, AB).status == "stale"
            m = m.refresh()
            times.append(tick() - t)
            if j == 0:
                disputed = travel(m, program, wire, AB)
                assert disputed.status == "disputed_field" and not disputed.inferred
                counters["blocked"]["conflict"] += 1
        after = travel(m, program, wire, AB, plan=plan)
        assert sha256(plan.dual).hexdigest() == frozen_reader
        assert after.status == "inferred"
        assert not np.allclose(result(before_plan), result(after))
        np.testing.assert_allclose(
            result(after), result(travel(m, program, wire, AB)), atol=ERROR, rtol=0.0
        )
        assert not trajectory_current(m, program, start)
        assert after.theta == start.theta == fixed and start.memory != after.memory
        assert wire == after.query.wire() == start.query.wire()
        expected = vec(target(alt, AB, maps))
        score(counters["changed"], expected, result(after))
        score(counters["read_only_M"], expected, result(control))
        # A registered rank-one update to the shared input projection only.
        # It sees A and the new witness B, never the expected composed response.
        delta = (vec(alt) - x)[:, None] @ x[None, :] / (x @ x)
        score(
            counters["weights_only_changed"], expected, flat(x + delta @ x, AB, program)
        )
        for who in protected:
            expected_other = vec(target(w.states[who], AB, maps))
            score(
                counters["protected"],
                expected_other,
                result(travel(m, program, w.queries[who], AB)),
            )
            p = vec(w.states[who])
            score(
                counters["weights_only_protected"],
                expected_other,
                flat(p + delta @ p, AB, program),
            )
        before = b.dumps()
        try:
            b.write(after.wire())
        except ValueError:
            counters["blocked"]["self_write"] += 1
        else:
            raise AssertionError("inferred frame admitted")
        assert b.dumps() == before and m.current()
        old, new = _signature(original), _signature(m)
        assert len(old) == len(new) and old != new
        probes.append(
            {
                "cycle": cycle,
                "frozen_dual": frozen_reader,
                "initial": original.generation,
                "changed": m.generation,
                "signal_byte_changes": sum(
                    p != q for p, q in zip(old, new, strict=True)
                ),
                "memory_delta_l2": float(
                    np.linalg.norm(
                        np.frombuffer(old, "<f8") - np.frombuffer(new, "<f8")
                    )
                ),
                "frame_bytes": len(after.wire()),
                "initial_value": start.inferred,
                "new_value": after.inferred,
            }
        )
        # Return to A through new evidence, with another intervening conflict.
        record(b, "obs-" + FIRST, FIRST, a, step + 2)
        m = m.refresh()
        score(
            counters["return"],
            vec(target(a, AB, maps)),
            result(travel(m, program, wire, AB)),
        )
        # Novel subject. These source identifiers have never occurred before.
        newcomer = f"new-{cycle}"
        q = read_packet(newcomer)
        assert travel(m, program, q, AB).status == "unknown"
        receipts = record(b, f"fresh-{cycle}", newcomer, alt, groups=("jade", "gold"))
        m = m.refresh()
        score(counters["new"], expected, result(travel(m, program, q, AB)))
        for rec, status in zip(
            receipts, ("insufficient_evidence", "unknown"), strict=True
        ):
            b.revoke(rec)
            m = m.refresh()
            refused = travel(m, program, q, AB)
            assert refused.status == status and not refused.inferred
            counters["blocked"][status] += 1
        assert sha256(program.packed()).hexdigest() == fixed
    replay = Memory.acquire(
        KnowledgeBody.restore(b.snapshot()), ("sense",), seed=seed, width=width
    )
    assert replay.generation == m.generation and travel(
        replay, program, wire, AB
    ) == travel(m, program, wire, AB)
    return {
        "seed": seed,
        "width": width,
        "query": w_hash,
        "theta": fixed,
        "measurements": dict(counters),
        "updates": timing(times),
        "probes": probes,
        "end_journal": len(b.dumps()),
        "replay": True,
    }


def run():
    panels = []
    tests = []
    for seed in SEEDS:
        source, maps, training = calibration(seed)
        program = freeze(source, HOME, ("a", "b"))
        for width in (256, 512):
            panels.append(panel(seed, width, program, maps, training))
            tests.append(cycles(seed, width, program, maps))
    return {
        "panels": panels,
        "cycles": tests,
        "absolute_tolerance": ERROR,
        "native": False,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "hashes": {
            f: sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
            for f in (
                "superposition.py",
                "joint.py",
                "trajectory.py",
                "bound_world.py",
                "bound_benchmark.py",
                "readplan.py",
                "relation_learning.py",
                "body.py",
                "contract.py",
            )
        },
    }


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, indent=2, sort_keys=True))
