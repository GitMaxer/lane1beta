"""Evaluate HKB-09 on held Flat owners. No held future enters the policy."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from itertools import permutations
from pathlib import Path

import numpy as np

from . import mesh_attention_capture as old
from .contract import encode, require
from .mesh_attention import (
    MODES,
    MetabolicState,
    _Cursor,
    _direct,
    _Sensor,
    _standard_weights,
)
from .mesh_benchmark import _rows, _scores, _split
from .mesh_capture import CUT, digest
from .mesh_dynamics import relative
from .mesh_error import ACTIONS, VERSION, ErrorAttention, _paired, _sample, conditional_positive
from .mesh_error_capture import SEEDS, load
from .mesh_memory import MeshMemory


def _loss_table(pred, truth):
    """Rows are paired queries. Columns are stop, global and variance."""
    return np.sum((pred - truth[:, None]) ** 2, axis=(2, 3, 4))


def _allocation(loss, actions, energy):
    """Exact random-assignment risk and hindsight bounds, never a deployment rule."""
    n = len(actions)
    require(loss.shape == (n, 3) and np.isfinite(loss).all() and (loss >= 0).all()
            and np.isfinite(energy) and energy > 0 and n in (8, 16)
            and actions.shape == (n,) and actions.dtype.kind in "iu"
            and np.isin(actions, range(3)).all(), "held panel")
    index = np.arange(n)
    spent = int(np.count_nonzero(actions))
    selected = float(loss[index, actions].sum())
    # Each query gets P(action) = count(action)/n under a uniform reassignment.
    matched = float(loss[:, actions].sum() / n)
    reduction = None if matched == 0 else float(1 - np.sqrt(selected / matched))
    savings = loss[:, 0] - loss[:, 1:].min(1)
    best = float(loss[:, 0].sum() - np.sort(savings)[::-1][:spent].sum())
    # Preserve within-topic dependence AND template slot. Enumerate 4! or 8!
    # permutations of action pairs. Descriptive randomization, not iid phrases.
    layout = np.array(list(permutations(range(n // 2))))
    labels = actions.reshape(-1, 2)[layout].reshape(len(layout), n)
    totals = loss[index, labels].sum(1)
    slots = [Counter(ACTIONS[int(x)] for x in actions.reshape(-1, 2)[:, j]) for j in (0, 1)]
    within_form = sum(n//2 - max(c.values()) for c in slots)
    return {
        "actions": [ACTIONS[i] for i in actions],
        "count": {k: int((actions == i).sum()) for i, k in enumerate(ACTIONS)},
        "mean_blocks": 8 + 8 * spent / n,
        "extra_reads": spent,
        "error": float(np.sqrt(selected / energy)),
        "matched": float(np.sqrt(matched / energy)),
        "reduction": reduction,
        "pass": reduction is not None and reduction >= 0.05 and spent <= n // 2,
        "oracle_same_depth_counts": float(np.sqrt(max(0.0, best) / energy)),
        "group_permutations": len(layout),
        "group_matched": float(np.sqrt(totals.mean() / energy)),
        "group_at_least_as_good": int(np.count_nonzero(totals <= selected + 1e-12)),
        "form_slot_action_counts": [dict(sorted(c.items())) for c in slots],
        "posthoc_minimum_changes_to_form_only": int(within_form),
        "form_only_assignment_degenerate": within_form == 0,
        "form_preserving_reduction": None if totals.mean() == 0 else float(1 - np.sqrt(selected / totals.mean())),
        "improved_if_extended": int(np.sum(savings > 0)),
        "improved_actual_extensions": int(np.sum(loss[index, actions] < loss[:, 0])),
    }


def _live(reader, owner, pin, prefix, sources, probe):
    """Use only the authorized frames. Apply four measured physiology states."""
    states = {k: MetabolicState(**arm["state"]) for k, arm in probe["arms"].items()}
    output = []
    waiting = []
    for z, source in zip(prefix, sources, strict=True):
        s = reader.capture(owner, CUT, z, source, expected=pin)
        empty = s.advance(states["empty"], expected_pin=s.pin)
        require(
            empty.status == "deferred" and not empty.measured and not s._cursor.indices,
            "energy debt",
        )
        low = s.advance(states["atp"], expected_pin=s.pin)
        other = reader.capture(owner, CUT, z, source, expected=pin)
        ado = other.advance(states["ado"], expected_pin=other.pin)
        require(low == ado and len(low.measured) == 8, "low-budget disagreement")
        ready = low.decision.action == "stop"
        require(
            (low.status == "evaluated" and ready)
            or (low.status == "pending" and not ready and not low.forecasts),
            "premature forecast",
        )
        waiting.append(other)
        pause = s.advance(states["empty"], expected_pin=s.pin)
        require(pause.status == "deferred" and not pause.forecasts, "pause leak")
        result = s.advance(states["normal"], expected_pin=s.pin)
        fresh = reader.capture(owner, CUT, z, source, expected=pin)
        require(
            result == fresh.advance(states["normal"], expected_pin=s.pin)
            and result.measured[:8] == low.measured
            and result.decision == low.decision
            and len(set(s._cursor.indices))
            == len(result.measured)
            == (8 if ready else (16 if reader._profile is None else reader._profile.blocks))
            and (not ready or result == low),
            "unstable resume",
        )
        output.append(result)
    return output, waiting


def _controls(model, fit, prefix):
    """Only held inputs and the training responses for direct ridge."""
    predictions, direct, previous = [], [], []
    for z in prefix:
        predictions.append([model.decode(_sample(z, r))[0] for r in model.routes])
        direct.append(
            [
                _direct(fit[:, :, 2:], _standard_weights(model.policy, _sample(z, r)))
                for r in model.routes
            ]
        )
        c = _Cursor(_Sensor(z))
        c.advance(model.policy, 8)
        previous.append(model.decode(c)[0])
    return np.array(predictions), np.array(direct), np.array(previous)


def _depth_curve(model, prefix, truth, mean):
    """Controls with a fixed prefix length, plus budget-matched interpolation."""
    result = {}
    lo, hi = int(np.floor(mean)), int(np.ceil(mean))
    for k, route in zip(ACTIONS[1:], model.routes[1:], strict=True):
        scores = {}
        for depth in sorted({8, 12, 16, lo, hi}):
            y = np.stack([model.decode(_sample(z, route[:depth]))[0] for z in prefix])
            scores[str(depth)] = relative(y, truth)
        # Expected normalized squared loss if exactly the fractional part of
        # the queries, selected uniformly, is assigned one more block.
        result[k] = {
            "curve": scores,
            "matched": float(
                np.sqrt(
                    (1 - (mean - lo)) * scores[str(lo)] ** 2
                    + (mean - lo) * scores[str(hi)] ** 2
                )
            ),
        }
    return result


def _audit(outputs, reader, predicted, truth, topics):
    statuses = Counter()
    both, issued = [], []
    for j, out in enumerate(outputs):
        require(
            out.status == "evaluated" and len(out.forecasts) == 2, "unfinished policy"
        )
        action = ACTIONS.index(out.decision.action)
        require(
            tuple(i for i, _ in out.measured) == reader._model.routes[action],
            "unexpected measurements",
        )
        for i, f in enumerate(out.forecasts):
            require(
                f.context == MODES[i]
                and not f.execution_permitted
                and f.factual_authority is None,
                "authority",
            )
            statuses[f.context + "." + f.status] += 1
            if f.status == "inferred":
                require(np.array_equal(f.frames, predicted[j, i]), "unmatched forecast")
                issued.append((j, i))
            else:
                require(not f.frames, "refusal leaked prediction")
        if all(f.status == "inferred" for f in out.forecasts):
            both.append(j)
    ix = tuple(zip(*issued, strict=True))
    direction = _direction_audit(reader, outputs, predicted, truth, topics, both)
    return {
        "status": dict(statuses),
        "individual": len(issued),
        "both": len(both),
        "error": relative(predicted[ix], truth[ix]) if issued else None,
        "pair_scores": _scores(predicted[both], truth[both]) if both else None,
        "direction_diagnostics": direction,
        "cal": {
            k: {
                mode: asdict(reader.calibration(k, mode)) for mode in (*MODES, "effect")
            }
            for k in (*ACTIONS, "policy")
        },
    }


def _direction_audit(reader, outputs, predicted, truth, topics, both):
    """Held residual containment and issuance are separate descriptive outcomes.

    This is called after all live decisions; no held future enters calibration
    or scheduling. The same topic's two phrasings form one dependent group.
    """
    require(len(outputs)==len(predicted)==len(truth)==len(topics), "paired held audit")
    actual = truth[:,0]-truth[:,1]
    effect = predicted[:,0]-predicted[:,1]
    dots = np.sum(actual*effect, axis=(1,2))
    residuals = np.linalg.norm((actual-effect).reshape(len(outputs), -1), axis=1)
    radii = [reader.observed_radius(out.decision.action) for out in outputs]
    misses = [bool(r > radius) for r,radius in zip(residuals,radii,strict=True)]
    if getattr(reader, "_policy_only", False):
        positive = [
            reader.permits_direction(v, o.decision.action)
            for v, o in zip(effect, outputs, strict=True)
        ]
    else:
        positive = [conditional_positive(v,r) for v,r in zip(effect,radii,strict=True)]
    passed = set(both)
    hypothetical = [i for i in both if positive[i]]
    def signs(ix):
        z = dots[list(ix)]
        return dict(total=len(z), correct=int((z>1e-10).sum()), wrong=int((z<-1e-10).sum()),
                    neutral=int((abs(z)<=1e-10).sum()))
    groups = sorted(set(topics))
    miss_groups = [g for g in groups if any(m for m,t in zip(misses,topics,strict=True) if t==g)]
    return dict(observed_calibration={k:reader.sign_envelope(k).metadata() for k in (*ACTIONS,"policy")},
                held_templates_exchangeable=False, coverage_established=False,
                sign_guard_applied=reader._sign_guard,
                held_phrases=len(outputs), held_groups=len(groups),
                held_radius_misses=sum(misses), held_group_radius_misses=len(miss_groups),
                whole_panel_sign=signs(range(len(outputs))), issued_pair_sign=signs(both),
                issued_pair_radius_misses=sum(misses[i] for i in both),
                conditional_positive_all=sum(positive),
                conditional_positive_among_issued=signs(hypothetical),
                withdraw_only=sum(out.forecasts[1].status=="inferred" and i not in passed
                                  for i,out in enumerate(outputs)),
                actual_direction_rows=[dict(topic=t,action=o.decision.action, residual=float(r),
                    observed_radius=rad, radius_miss=m, conditional_positive=p,
                    direction_dot=float(dot), paired_issued=i in passed)
                    for i,(t,o,r,rad,m,p,dot) in enumerate(zip(topics,outputs,residuals,radii,misses,positive,dots,strict=True))])


def _compact_gate(report):
    """Preserve aggregate checks, omit all individual and per-topic values."""
    direction = report["direction_diagnostics"]
    return {
        **report,
        "direction_diagnostics": {
            k: v for k, v in direction.items()
            if k not in ("actual_direction_rows", "observed_calibration")
        },
        "calibration_radii": {
            k: v["observed_radius"] for k, v in direction["observed_calibration"].items()
        },
    }


def _guard_audit(reader, original, guarded, predicted, truth, topics):
    """Check that the optional radius can only suppress an otherwise valid pair."""
    report = _compact_gate(_audit(guarded, reader, predicted, truth, topics))
    del report["cal"]  # shared with the primary run
    radii = [reader.observed_radius(out.decision.action) for out in guarded]
    residual = (predicted[:, 0] - predicted[:, 1]) - (truth[:, 0] - truth[:, 1])
    outside = np.linalg.norm(residual, axis=(1, 2)) > radii
    eligible, retained = [], []
    for i, (a, b) in enumerate(zip(original, guarded, strict=True)):
        require(
            a.pin != b.pin and a.measured == b.measured and a.decision == b.decision,
            "effect guard changed sensing",
        )
        expected = [f.status for f in a.forecasts]
        if expected == ["inferred", "inferred"]:
            eligible.append(i)
            if reader.permits_direction(predicted[i, 0] - predicted[i, 1], b.decision.action):
                retained.append(i)
            else:
                expected[0] = "conditional_direction_refusal"
        require([f.status for f in b.forecasts] == expected, "guard changed admission")
    inside = [i for i in retained if not outside[i]]
    if inside:
        check = _scores(predicted[inside], truth[inside])
        require(check["correct"] == len(inside), "effect bound violated")
    return {
        **report,
        "policy_only": reader._policy_only,
        "additional_refusals": len(eligible) - len(retained),
        "outside_all": int(outside.sum()),
        "outside_eligible": int(outside[eligible].sum()),
        "outside_retained": int(outside[retained].sum()),
        "inside_retained": len(inside),
    }


def _revise(memory, rows, reader, sessions, results, prefix, sources, guarded=()):
    """Revoke one whole fit subject on both arms, then reacquire."""
    before = memory.generation
    require(memory.revise(rows, expected=before) == before, "sham changed generation")
    remove = tuple(r for r in rows if r.group == rows[0].group)
    after = memory.revise(revoke=tuple(w.receipt() for w in remove), expected=before)
    high = MetabolicState(1.0, 0.0)
    require(
        all(
            s.advance(high, expected_pin=s.pin).status == "stale"
            for s in (*sessions, *guarded)
        ),
        "old receipt after revocation",
    )
    owner = rows[0].owner
    changed = ErrorAttention(memory, owner, CUT, expected=after, conditional_sign=reader._sign_guard)
    difference = Counter()
    for z, src, prior in zip(prefix, sources, results, strict=True):
        session = changed.capture(owner, CUT, z, src, expected=after)
        out = session.advance(high, expected_pin=session.pin)
        difference["different_first_eight"] += int(
            prior.measured[:8] != out.measured[:8]
        )
        difference["different_action"] += int(
            prior.decision.action != out.decision.action
        )
        difference["different_status"] += int(
            [f.status for f in prior.forecasts] != [f.status for f in out.forecasts]
        )
    restored = memory.revise(remove, expected=after)
    fresh = ErrorAttention(memory, owner, CUT, expected=restored, conditional_sign=reader._sign_guard)
    require(
        not reader.current() and not changed.current() and fresh.current(),
        "generation reuse",
    )
    for z, src, old_result in zip(prefix, sources, results, strict=True):
        s = fresh.capture(owner, CUT, z, src, expected=restored)
        new = s.advance(high, expected_pin=s.pin)
        require(
            new.pin != old_result.pin
            and new.measured == old_result.measured
            and new.decision == old_result.decision
            and [(f.status, f.frames) for f in old_result.forecasts]
            == [(f.status, f.frames) for f in new.forecasts],
            "inexact restoration",
        )
    return {
        "revoked": len(remove),
        "sham_unchanged": True,
        "stale": len(sessions),
        "guarded_stale": len(guarded),
        "restored": len(results),
        **difference,
    }


def evaluate(data, meta, *, conditional_sign=False):
    parts, overlaps = _split(data, meta)
    require(
        all(
            v["repeated_prefixes"] == v["seen_in_previous"] == 0
            for v in overlaps.values()
        ),
        "cross-partition overlap",
    )
    prefix = parts["test"][:, 0, :2].copy()
    held = [
        w
        for w in meta["witnesses"]
        if w["partition"] == "test" and w["mode"] == MODES[0]
    ]
    topics = [w["topic"] for w in held]
    require(
        topics[::2] == topics[1::2] and len(set(topics)) == len(held) // 2,
        "topic pairing",
    )
    sources = [w["prompt_sha"] for w in held]
    memory = MeshMemory(meta["owner"], 256, CUT, 5, rms=True)
    rows = _rows(data, meta)
    gen = memory.revise(rows, expected=memory.generation)
    reader = ErrorAttention(memory, meta["owner"], CUT, expected=gen, conditional_sign=conditional_sign)
    fit, _ = _paired(memory, meta["owner"], CUT, gen)
    results, paused = _live(reader, meta["owner"], gen, prefix, sources, meta["probe"])
    alternatives, waiting = {}, []
    if not conditional_sign:
        for label, policy_only in (("guard", True), ("wave19", False)):
            guard = ErrorAttention(
                memory, meta["owner"], CUT, expected=gen,
                conditional_sign=True, policy_only=policy_only,
            )
            outputs, sessions = _live(guard, meta["owner"], gen, prefix, sources, meta["probe"])
            alternatives[label] = guard, outputs
            waiting.extend(sessions)
    actions = np.array([ACTIONS.index(out.decision.action) for out in results])
    estimates, direct, previous = _controls(reader._model, fit, prefix)
    # First use of test futures for scoring. Never pass them to the live reader.
    truth = parts["test"][:, :, 2:]
    loss = _loss_table(estimates, truth)
    energy = float(np.sum(truth**2))
    allocation = _allocation(loss, actions, energy)
    ix = np.arange(len(actions)), actions
    selected = estimates[ix]
    controls = _depth_curve(reader._model, prefix, truth, allocation["mean_blocks"])
    gates = _audit(results, reader, selected, truth, topics)
    decisions = [asdict(out.decision) for out in results]
    enforced = [int(a != 0) for a in actions]
    compare = {k: _scores(estimates[:, j], truth) for j, k in enumerate(ACTIONS)}
    # Is the learned choice of *where* to read useful with the same stops?
    for j, k in enumerate(ACTIONS[1:], 1):
        compare["same_stops_" + k] = _scores(
            estimates[np.arange(len(actions)), np.array(enforced) * j], truth
        )
    compare["hkb08_local_8"] = _scores(previous, truth)
    compare["standard_direct"] = _scores(direct[ix], truth)
    return {
        "capture": {k: v for k, v in meta.items() if k != "witnesses"},
        "witnesses_sha": sha256(encode(meta["witnesses"])).hexdigest(),
        "prefix_sha": digest(prefix),
        "splits": overlaps,
        "generation": gen,
        "silent_ticks": sum(s == 0 for w in meta["witnesses"] for s in w["spikes"]),
        "silent_mesh": int(np.all(data == 0, axis=-1).sum()),
        "primary": allocation,
        "pre_gate": _scores(selected, truth),
        "controls": compare,
        "fixed_depth": controls,
        "gate": gates,
        **{
            label: _guard_audit(guard, results, outputs, selected, truth, topics)
            for label, (guard, outputs) in alternatives.items()
        },
        "energy": energy,
        "squared_error": loss.tolist(),
        "decisions": decisions,
        "orders": reader._model.routes,
        "physiology": {
            "empty_deferred": len(actions),
            "equal_atp_ado": len(actions),
            "low_pending": int(np.count_nonzero(actions)),
            "matched_resume": len(actions),
        },
        "revision": _revise(
            memory, rows, reader, paused, results, prefix, sources, waiting
        ),
    }


def run(folder, development=False, *, conditional_sign=False):
    loader = old.load if development else load
    seeds = old.PRIMARY + old.REPEAT if development else SEEDS
    records = []
    for seed in seeds:
        data, meta = loader(folder / f"mesh-{seed}.npz")
        require(meta["seed"] == seed, "seed mismatch")
        record = evaluate(data, meta, conditional_sign=conditional_sign)
        records.append(record)
        score = record["primary"]
        print(
            seed,
            score["count"],
            score["mean_blocks"],
            score["reduction"],
            "both",
            record["gate"]["both"],
            flush=True,
        )
    require(len({r["capture"]["owner"] for r in records}) == len(seeds), "owner reuse")
    return {
        "version": VERSION,
        "development": development,
        "conditional_sign": conditional_sign,
        "seeds": seeds,
        "actions": ACTIONS,
        "records": records,
    }


def aggregate(result):
    """Publish counts, scores and replay digests without the individual decisions."""
    records = []
    for r in result["records"]:
        primary = {k: v for k, v in r["primary"].items() if k != "actions"}
        capture = {
            k: r["capture"][k]
            for k in ("seed", "ticks", "torch", "numpy", "rollback_exact", "mesh_sha")
        }
        records.append({
            "primary": primary,
            "gate": _compact_gate(r["gate"]),
            "capture": capture,
            **{k: r[k] for k in (
                "splits", "silent_ticks", "silent_mesh", "pre_gate", "controls",
                "fixed_depth", "guard", "wave19", "physiology", "revision",
            ) if k in r},
        })
    return {
        **result,
        "records": records,
        "passed_owners": sum(r["primary"]["pass"] for r in records),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--conditional-sign", action="store_true", help="experimental observed-radius refusal, not calibrated coverage")
    parser.add_argument("--aggregate", action="store_true", help="omit per-query data")
    args = parser.parse_args()
    result = run(args.traces, args.development, conditional_sign=args.conditional_sign)
    if args.aggregate:
        result = aggregate(result)
    args.out.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
