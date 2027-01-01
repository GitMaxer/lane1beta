"""Predeclared comparisons with blinded continuation and matched causal challenges."""

import argparse
import json
from collections import Counter, defaultdict
from math import prod
from pathlib import Path

import numpy as np

from ..active_causality.model import TOLERANCE
from ..active_causality.world import NATIVE
from .intervention import plan
from .memory import Journal, Unresolved, qualify
from .sandbox import AUDIT, TEST, TRAIN, WINDOWS, World

DEV = range(8101, 8107)
HELD = range(8201, 8213)
START = TRAIN + AUDIT


def score_predictions(w, model, *, coupled=True):
    state = model.state
    net = model.network
    scores = Counter()
    for i, a in enumerate(w.commands[START:]):
        state = net.step(state, a, coupled=coupled)
        y = net.signal(state)
        good = np.linalg.norm(y - w.signals[START + i + 1]) <= TOLERANCE
        scores["hits" if good else "errors"] += 1
        scores["late_hits"] += int(good and i >= TEST // 2)
    return scores


def joint(w, log, review):
    """Strong visible baseline. Also let it use review observations and the last input."""
    chart = log.chart
    states = [tuple(r) for r in log.bits[: len(log.actions)]]
    states.extend(tuple(chart.encode(r.before)) for r in review)
    current = tuple(chart.encode(w.signals[START]))
    states.append(current)
    table = defaultdict(Counter)
    for x, a, y in zip(
        states[:-1],
        log.actions + tuple(e.command for e in review),
        states[1:],
        strict=True,
    ):
        table[x, a][y] += 1
    scores = Counter(cells=len(table))
    for k, a in enumerate(w.commands[START:]):
        counts = table.get((current, a))
        if counts:
            current = counts.most_common(1)[0][0]
        else:
            scores["unseen"] += 1
        good = (
            np.linalg.norm(chart.decode(current) - w.signals[START + k + 1])
            <= TOLERANCE
        )
        scores["hits" if good else "errors"] += 1
    return scores


def challenge(w, model):
    """Map inferred modules to true writers here only. Never return answers to fitting."""
    net = model.network
    groups = net.chart.groups
    scores = Counter(links=len(net.links))
    if set(groups) != set(w.groups):
        scores["bad_partition"] += 1
        return scores
    ids = [w.groups.index(g) for g in groups]
    expected = {(ids.index(i), ids.index(j)) for i, j in w.links}
    scores["tp"] = len(set(net.links) & expected)
    scores["fp"] = len(set(net.links) - expected)
    scores["exact_links"] = int(set(net.links) == expected)
    scores["local_states"] = sum(len(p.law.edges) for p in net.processes)
    scores["state_counts_ok"] = int(
        all(
            len(p.law.edges) == len(w.spec[ids[i]].actions[0])
            for i, p in enumerate(net.processes)
        )
    )
    for parent, child in net.links:
        probe = plan(model, child)
        if probe is None:
            scores["no_probe"] += 1
            continue
        scores["probes"] += 1
        left, right = probe.words
        scores["probe_commands"] += len(left) + len(right)
        estimates = [model.project(word) for word in probe.words]
        before = w.advance(w.states[START], probe.prepare)
        other = w.step(before, probe.change)
        same = np.linalg.norm(w.signal(before) - w.signal(other)) <= TOLERANCE
        u, v = (w.advance(w.states[START], word) for word in probe.words)
        j = ids[child]
        diverged = w.spec[j].bit(u[j]) != w.spec[j].bit(v[j])
        both = all(
            np.linalg.norm(x - w.signal(y)) <= TOLERANCE
            for x, y in zip(estimates, (u, v), strict=True)
        )
        hidden = net.processes[child].gate.phase is not None
        scores["hidden"] += int(hidden)
        scores["witnessed"] += int(diverged and both and (not hidden or same))
        scores["hidden_witnessed"] += int(diverged and both and hidden and same)
    return scores


def episode(w):
    history, review = w.observations()
    size = prod(len(m.actions[0]) for m in w.spec)
    costs = Counter(
        worlds=1,
        expected_groups=len(w.spec),
        expected_links=len(w.links),
        dense_cells=size * len(w.wiring),
        combinations=size,
        train=TRAIN,
        review=AUDIT,
        test=TEST,
        missing=sum(e.after is None for e in history + review),
    )
    seen = set(w.states[: START + 1])
    costs["novel_joint"] = sum(s not in seen for s in w.states[START + 1 :])
    return history, review, costs


def add(row, prefix, counts):
    for k, n in counts.items():
        row[prefix + k] += n


def structure(w):
    history, review, row = episode(w)
    try:
        log = Journal.learn(history, len(w.wiring))
        row["partition"] = int(set(log.chart.groups) == set(w.groups))
        add(row, "joint_", joint(w, log, review))
        try:
            qualify(log, review, independent=True)
            row["independent_open"] += 1
        except Unresolved:
            row["independent_closed"] += 1
        model = qualify(log, review)
    except Unresolved as exc:
        row["status_" + str(exc)] += 1
        row["skip"] += TEST
        return row, None
    row["accepted"] += 1
    row["cells"] += model.network.cells
    add(row, "", challenge(w, model))
    add(row, "", score_predictions(w, model))
    add(row, "off_", score_predictions(w, model, coupled=False))
    return row, model


def transfer(w, source, decoy):
    history, review, _ = episode(w)
    results = {}
    for n in WINDOWS:
        metrics = Counter(
            worlds=1,
            train=n,
            review=AUDIT,
            test=TEST,
            missing=sum(e.after is None for e in history[-n:] + review),
        )
        try:
            log = Journal.learn(history[-n:], len(w.wiring))
        except Unresolved as exc:
            log = None
            metrics["chart_" + str(exc)] += 1
        for label, origin, flags in (
            ("cold", None, {}),
            ("raw", source, {"align": False}),
            ("aligned", source, {}),
            ("mixed", source, {"fallback": True}),
            ("decoy", decoy, {}),
        ):
            key = label + "_"
            if log is None or (label != "cold" and origin is None):
                metrics[key + ("no_chart" if log is None else "no_source")] += 1
                metrics[key + "skip"] += TEST
                continue
            try:
                model = qualify(log, review, source=origin, **flags)
            except Unresolved as exc:
                metrics[key + str(exc)] += 1
                metrics[key + "skip"] += TEST
                continue
            metrics[key + "accepted"] += 1
            metrics[key + "imported"] += sum(
                p.imported for p in model.network.processes
            )
            totals = score_predictions(w, model)
            add(metrics, key, totals)
            metrics[key + "unsafe"] += int(totals["errors"] > 0)
            info = challenge(w, model)
            for k in ("exact_links", "fp", "tp", "witnessed", "probes"):
                metrics[key + k] += info[k]
        results[str(n)] = metrics
    return results


def pack(rows):
    totals = Counter()
    for r in rows.values():
        totals.update(r)
    fields = sorted(totals)
    return {
        "totals": dict(totals),
        "fields": fields,
        "runs": {k: [row[x] for x in fields] for k, row in rows.items()},
    }


def group(seeds, kind="synthetic", folder=None):
    rows = defaultdict(dict)
    for seed in seeds:
        key = str(seed)
        sources = {}
        for scenario in ("independent", "chain", "feedback", "decoy", "wide"):
            if scenario == "wide" and kind != "synthetic":
                continue
            w = World(seed, scenario, kind, folder)
            row, model = structure(w)
            rows[scenario][key] = row
            sources[scenario] = model
        for scenario in ("target", "foreign"):
            w = World(seed, scenario, kind, folder)
            result = transfer(w, sources["chain"], sources["decoy"])
            for n, row in result.items():
                rows[scenario + "_" + n][key] = row
    return {k: pack(v) for k, v in rows.items()}


def demo(seed):
    w = World(seed, "chain")
    stats, memory = structure(w)
    if memory is None:
        return {"seed": seed, "result": dict(stats)}
    net = memory.network
    details = []
    for i, p in enumerate(net.processes):
        probe = plan(memory, i)
        details.append(
            {
                "process": i,
                "commands": net.chart.groups[i],
                "phase": memory.state[i],
                "edges": p.law.edges,
                "outputs": p.law.outputs,
                "switched": p.law.switched,
                "gate": vars(p.gate) if p.gate else None,
                "contrast": probe.words if probe else None,
            }
        )
    return {"seed": seed, "processes": details, "result": dict(stats)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--demo", type=int)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--dev-only", action="store_true")
    args = parser.parse_args()
    if args.demo is not None:
        print(json.dumps(demo(args.demo), indent=2))
        return
    results = {"dev": group(DEV)}
    if not args.dev_only:
        results["held"] = group(HELD)
        if args.native:
            for kind in ("events", "pooled"):
                results[kind] = group(NATIVE, kind, args.native)
    if args.check:
        expected = json.loads(Path(__file__).with_name("results.json").read_text())
        if any(expected[k] != v for k, v in results.items()):
            raise SystemExit("different process-memory results")
        print("Exact replay:", ", ".join(results))
    else:
        print(json.dumps(results, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
