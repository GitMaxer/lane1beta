"""Evaluate HKB-07 on matched physical interventions and unseen owner diagnostics."""
from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .contract import require
from .mesh_capture import CUT, MODES, REPLICATION, SEEDS, TICKS, digest, read
from .mesh_dynamics import relative, train
from .mesh_memory import MeshMemory, Witness, direct, select

CONTROLS = ("persistence", "phase_mean", "direct", "pooled")


def _rows(data, meta):
    rows = []
    for z, w in zip(data, meta["witnesses"], strict=True):
        if w["partition"] in ("fit", "cal"):
            rows.append(Witness.measured(meta["owner"], w["mode"], w["prompt_sha"],
                                         w["topic"], w["partition"], CUT, z[CUT-2:]))
    return tuple(rows)


def _contrast(pred, target):
    """Sign is the dot product between measured and predicted intervention effects."""
    d = target[:, 0]-target[:, 1]
    p = pred[:, 0]-pred[:, 1]
    score = np.sum(p*d, axis=(1, 2))
    good = int(np.sum(score > 1e-10))
    bad = int(np.sum(score < -1e-10))
    return dict(correct=good, wrong=bad, refused=len(d)-good-bad,
                effect_error=relative(p, d))


def _scores(pred, target):
    return dict(roll=relative(pred, target), last=relative(pred[:, :, -1], target[:, :, -1]),
                **_contrast(pred, target),
                by_mode=[relative(pred[:, i], target[:, i]) for i in range(len(MODES))])


def _change(memory, rows, prefix):
    old = memory.generation
    a, b = [memory.channel(k) for k in MODES]
    remove = tuple(r for r in rows if r.context == MODES[0])
    revoked = memory.revise(revoke=tuple(r.receipt() for r in remove), expected=old)
    owner = rows[0].owner
    assert memory.predict(owner, MODES[0], CUT, prefix, expected=old).status == "stale"
    assert memory.predict(owner, MODES[0], CUT, prefix, expected=revoked).status == "unknown_context"
    assert memory.channel(MODES[1]) is b
    restored = memory.revise(remove, expected=revoked)
    assert memory.channel(MODES[0]) == a and memory.channel(MODES[1]) is b
    assert len({old, revoked, restored}) == 3
    return dict(removed=len(remove), stale_blocked=True, restored_equal=True, sibling_reused=True)


def _split(data, meta):
    parts = {}
    groups, prompts = {}, {}
    overlaps = {}
    seen, seen_prefix = set(), set()
    for part in ("fit", "cal", "test"):
        indices = []
        for i, witness in enumerate(meta["witnesses"]):
            if witness["partition"] == part:
                require(groups.setdefault(witness["topic"], part) == part
                        and prompts.setdefault(witness["prompt_sha"], part) == part,
                        "source overlap")
                indices.append(i)
        z = data[indices].reshape(-1, 2, TICKS, data.shape[-1])
        parts[part] = z[:, :, CUT-2:]
        ids = [digest(v) for v in data[indices]]
        prefixes = [digest(v[CUT-2:CUT]) for v in data[indices[::2]]]
        overlaps[part] = dict(distinct_prefixes=len(set(prefixes)),
                              repeated_prefixes=sum(k in seen_prefix for k in prefixes),
                              rows=len(ids), distinct=len(set(ids)),
                              seen_in_previous=sum(k in seen for k in ids),
                              identical_branches=int(np.all(z[:, 0] == z[:, 1], axis=(1, 2)).sum()))
        seen.update(ids)
        seen_prefix.update(prefixes)
    return parts, overlaps


def _raw(fit, cal, prefix, paths):
    """Prefix ends at CUT. No code in this function receives future test frames."""
    forecast = {k: [] for k in ("bounded", "no_cap", "no_history", "ridge_only",
                                 "persistence", "phase_mean", "direct", "direct_last",
                                 "pooled", "swapped", "scrambled_history")}
    pooled, _ = select(*(p.reshape(-1, *p.shape[2:]) for p in (fit, cal)))
    for i, path in enumerate(paths):
        x = fit[:, i]
        z = prefix[:, i]
        forecast["bounded"].append(path.predict(z))
        forecast["no_cap"].append(train(x, path.history, bounded=False).predict(z))
        forecast["no_history"].append(train(x).predict(z))
        forecast["ridge_only"].append(train(x, 0., bounded=False, isotropic=False).predict(z))
        forecast["persistence"].append(np.repeat(z[:, 1:2], x.shape[1]-2, axis=1))
        forecast["phase_mean"].append(np.broadcast_to(x[:, 2:].mean(0), (len(z), *x[:, 2:].shape[1:])))
        forecast["direct"].append(direct(x, z))
        # Last-frame flat baseline, matching the same objective and regularization.
        flat = x.copy()
        flat[:, 0] = 0.
        last = z.copy()
        last[:, 0] = 0.
        forecast["direct_last"].append(direct(flat, last))
        forecast["pooled"].append(pooled.predict(z))
        forecast["swapped"].append(paths[1-i].predict(z))
        altered = z.copy()
        altered[:, 0] = np.roll(z[:, 0], 1, axis=0)
        forecast["scrambled_history"].append(path.predict(altered))
    return {k: np.stack(v, axis=1) for k, v in forecast.items()}


def _recenter(paths, fit, prefix, *, permutation=None, scalar=False):
    """Diagnostic transfer. Re-estimate only means, never target-owner slopes."""
    arms = []
    for i, path in enumerate(paths):
        center = fit[:, i].mean(0)
        anchor = prefix[:, i, 0] - center[0]
        z = prefix[:, i, 1] - center[1]
        forecast = []
        for j, step in enumerate(path.steps):
            x = (1-path.history)*z + path.history*anchor
            if scalar:
                z = step.rho*x
            else:
                if permutation is not None:
                    x = x[:, permutation]
                z = step.apply(x) - np.frombuffer(step.bias, "<f8")
                if permutation is not None:
                    z = z[:, np.argsort(permutation)]
            forecast.append(center[j+2]+z)
        arms.append(np.stack(forecast, axis=1))
    return np.stack(arms, axis=1)


def _orientation(paths, fit, prefix, target):
    """A fixed permutation across all phases and both arms for each sham."""
    rng = np.random.default_rng(11737)
    scores = []
    for _ in range(32):
        p = rng.permutation(fit.shape[-1])
        scores.append(relative(_recenter(paths, fit, prefix, permutation=p), target))
    aligned = relative(_recenter(paths, fit, prefix), target)
    return dict(trials=32, better_than_aligned=sum(v < aligned for v in scores),
                median=float(np.median(scores)), minimum=min(scores), maximum=max(scores))


def evaluate(data, meta, frozen=None):
    parts, overlaps = _split(data, meta)
    fit, cal, held = (parts[p] for p in ("fit", "cal", "test"))
    memory = MeshMemory(meta["owner"], data.shape[-1], CUT, TICKS-CUT)
    rows = _rows(data, meta)
    started = perf_counter_ns()
    generation = memory.revise(rows, expected=memory.generation)
    build_ms = (perf_counter_ns()-started)/1e6
    channels = [memory.channel(k) for k in MODES]
    info = dict(seed=meta["seed"], owner=meta["owner"], mesh_sha=meta["mesh_sha"],
                ticks=meta["ticks"], rollback=meta["rollback_exact"], partitions=overlaps,
                zero_mesh_ticks=int(np.all(data == 0, axis=-1).sum()),
                no_spike_ticks=sum(v == 0 for w in meta["witnesses"] for v in w["spikes"]),
                memory=generation, cost=memory.allocation(), build_ms=build_ms,
                status={ch.context: ch.status for ch in channels})
    if any(ch.path is None for ch in channels):
        info["refusal"] = "missing path"
        return info, None
    paths = [ch.path for ch in channels]
    info["channels"] = [dict(context=c.context, history=c.path.history, proof=c.evidence,
                             validation=c.validation, path=c.path.digest,
                             gain=[s.gain for s in c.path.steps],
                             raw_gain=[s.raw_gain for s in c.path.steps]) for c in channels]
    prefix = held[:, :, :2].copy()
    predicted = _raw(fit, cal, prefix, paths)
    if frozen is not None:
        # Shadow only. The public reader refuses cross-owner bindings.
        predicted["other_owner"] = np.stack([path.predict(prefix[:, i])
                                              for i, path in enumerate(frozen)], axis=1)
        predicted["other_recentered"] = _recenter(frozen, fit, prefix)
        predicted["other_scalar"] = _recenter(frozen, fit, prefix, scalar=True)
    predicted["local_scalar"] = _recenter(paths, fit, prefix, scalar=True)
    target = held[:, :, 2:]
    rms = MeshMemory(meta["owner"], data.shape[-1], CUT, TICKS-CUT, rms=True)
    rms.revise(rows, expected=rms.generation)
    alternate = [rms.channel(k) for k in MODES]
    predicted["rms"] = np.stack([c.path.predict(prefix[:, i])
                                  for i, c in enumerate(alternate)], axis=1)
    info["rms"] = [dict(context=c.context, history=c.path.history, status=c.status,
                        validation=c.validation, path=c.path.digest, sensitivity=c.path.sensitivity(),
                        gain=[s.gain for s in c.path.steps]) for c in alternate]
    packed = MeshMemory(meta["owner"], data.shape[-1], CUT, TICKS-CUT, compact=True)
    packed.revise(rows, expected=packed.generation)
    small = [packed.channel(k) for k in MODES]
    require([ch.status for ch in small] == [ch.status for ch in channels], "changed admission")
    info["compact_cost"] = packed.allocation()
    info["compact_ranks"] = [[step.rank for step in c.path.steps] for c in small]
    predicted["compact"] = np.stack([c.path.predict(prefix[:, i])
                                      for i, c in enumerate(small)], axis=1)
    info["local_permutations"] = _orientation(paths, fit, prefix, target)
    if frozen is not None:
        info["transfer_permutations"] = _orientation(frozen, fit, prefix, target)
    scores = {k: _scores(v, target) for k, v in predicted.items()}
    best = min((*CONTROLS, "direct_last"), key=lambda k: scores[k]["roll"])
    disjoint = all(not v["seen_in_previous"] and not v["repeated_prefixes"]
                   for v in overlaps.values())
    info["physically_disjoint"] = disjoint
    passed = disjoint and scores["bounded"]["roll"] < .95*scores[best]["roll"]
    result = []
    times = []
    for idx, z in enumerate(prefix):
        for i, branch in enumerate(MODES):
            t = perf_counter_ns()
            answer = memory.predict(meta["owner"], branch, CUT, z[i], expected=generation)
            times.append((perf_counter_ns()-t)/1e6)
            if answer.status == "inferred":
                np.testing.assert_allclose(answer.frames, predicted["bounded"][idx, i], atol=1e-10)
            result.append(answer.status)
    pair = scores["bounded"]
    info["prompts_better_than_control"] = sum(
        relative(predicted["bounded"][i], v) < relative(predicted[best][i], v)
        for i, v in enumerate(target))
    admitted = all(r == "inferred" for r in result)
    gated = ({k: pair[k] for k in ("correct", "wrong", "refused")} if admitted
             else dict(correct=0, wrong=0, refused=len(prefix)))
    rms_pair = scores["rms"]
    rms_admitted = True
    for j, prefix_pair in enumerate(prefix):
        for i, context in enumerate(MODES):
            frame = rms.predict(meta["owner"], context, CUT, prefix_pair[i], expected=rms.generation)
            if frame.status == "inferred":
                np.testing.assert_allclose(frame.frames, predicted["rms"][j, i], atol=1e-10)
            else:
                rms_admitted = False
    info["rms_gated_pairs"] = ({k: rms_pair[k] for k in ("correct", "wrong", "refused")}
                                if rms_admitted else dict(correct=0, wrong=0, refused=len(prefix)))
    info["rms_achieved_margin"] = disjoint and rms_pair["roll"] < .95*scores[best]["roll"]
    info.update(scores=scores, best_control=best, achieved_margin=passed,
                gated_pairs=gated, accepted_reads=result.count("inferred"),
                read_median_ms=float(np.median(times)),
                calibration_passed=admitted, change=_change(memory, rows, prefix[0, 0]))
    return info, paths


def run(folder, seeds=SEEDS):
    results = []
    first = None
    for seed in seeds:
        file = folder/f"mesh-{seed}.npz"
        data, meta = read(file)
        require(meta["seed"] == seed, "wrong seed")
        info, paths = evaluate(data, meta, first)
        if seed == seeds[0]:
            first = paths
        info["file_sha"] = sha256(file.read_bytes()).hexdigest()
        results.append(info)
    return dict(protocol="hkb.mesh.v1", cut=CUT, ticks=TICKS, torch=meta["torch"],
                numpy=meta["numpy"], assets=meta["assets"], runs=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces", required=True, type=Path)
    parser.add_argument("--replication", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.traces, REPLICATION if args.replication else SEEDS),
                     indent=2, allow_nan=False))
