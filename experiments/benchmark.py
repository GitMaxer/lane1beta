"""Run from the repository root with python -m experiments.benchmark."""
from collections import Counter
from dataclasses import asdict, replace
import argparse
import json
import platform
from pathlib import Path
from time import perf_counter
import numpy as np
from hkb import Chart, discover, qualified_read, read, Journal, diagnose
from hkb.core import digest
from hkb.geometry import LocalFrame
from .worlds import generate, FLAGS, ROLES

SEEDS = (1701, 1717, 1741)
SIZES = (1000, 5000, 10000)


def learn(split, seed):
    a, b = list(split.vocab)[:2]
    fit, verify = (Chart(split.visible, s, split.vocab[s], ROLES, seed=seed)
                   for s in (a, b))
    return [discover(split.visible, fit, verify, head="h", guard=("mode", value),
                     candidates=ROLES) for value in FLAGS]


def test_geometry(split, laws, seed):
    # No hidden values or targets are read before all methods return predictions.
    world = split.visible
    rng = np.random.default_rng(seed + 50000)
    outputs = {}
    memory, ranks, elapsed = Counter(), Counter(), Counter()
    residual, frames = {}, []
    for scope in list(split.vocab)[2:]:
        names = split.vocab[scope]
        t = perf_counter()
        answers = [read(world, laws, scope, name) for name in names]
        elapsed["audit_graph"] += perf_counter() - t
        assert all(a.status == "inferred" and len(a.values) == 1 for a in answers)
        by_flag = {law.guard[1]: law.path for law in laws}
        paths = [by_flag[world.lookup(scope, k, "mode")[0].obj] for k in names]
        # Direct dictionary lookup is a strong, uncompressed control.
        t = perf_counter()
        for name, path in zip(names, paths):
            m = world.lookup(scope, name, path[0])[0].obj
            outputs[name] = {"graph": world.lookup(scope, m, path[1])[0].obj}
        elapsed["bare_graph"] += perf_counter() - t
        for width, method in ((16, "dual"), (32, "dual"), (64, "dual"),
                              (128, "hebb"), (128, "dual")):
            key = f"{method}{width}"
            t = perf_counter()
            chart = Chart(world, scope, names, ROLES, width, seed, method)
            elapsed["compile_" + key] += perf_counter() - t
            memory[key] += chart.nbytes
            ranks[key] += sum(op.rank for op in chart.ops.values())
            residual[key] = max(residual.get(key, 0), max(op.fit_rms for op in chart.ops.values()))
            x = chart.encode(names)
            def batch(label, route, states):
                start = perf_counter()
                z = np.zeros_like(states)
                for pair in sorted(set(route)):
                    mask = [i for i, v in enumerate(route) if v == pair]
                    z[mask] = chart.follow(states[mask], pair)
                labels = chart.decode(z, "node")
                elapsed["batch_" + label] += perf_counter() - start
                for n, value in zip(names, labels):
                    outputs[n][label] = value
            batch(key, paths, x)
            if method == "dual":
                noise = rng.normal(size=x.shape)
                noise /= np.linalg.norm(noise, axis=1, keepdims=True)
                batch(key + "_noise", paths, x + 0.5*noise)
            if width == 128 and method == "dual":
                batch("reversed", [p[::-1] for p in paths], x)
                batch("fixed_mode", [laws[0].path]*len(names), x)
                batch("shuffled", paths, x[rng.permutation(len(x))])
                # Same local input, change only basis support. The basis growth
                # depends on the operator's image, not the withheld head.
                frame = LocalFrame.around(x[:8])
                op = chart.ops["a"]
                expanded = frame.expand(op)
                frames.append([float(np.mean(f.step(op, x[:8] @ f.q)[1]))
                               for f in (frame, expanded)] + [expanded.q.shape[1]])
            t = perf_counter()
            for n in names:
                checked = qualified_read(world, chart, laws, n)
                outputs[n][key + "_accepted"] = checked.value
                assert checked.value in (None, outputs[n][key])
            elapsed["qualified_" + key] += perf_counter() - t
    # Open the withheld labels once, for scoring only.
    truth = {f.subject: f.obj for f in split.hidden}
    assert truth.keys() == outputs.keys()
    metrics = {}
    for key in sorted(next(iter(outputs.values()))):
        right = sum(row[key] == truth[k] for k, row in outputs.items())
        abstained = sum(row[key] is None for row in outputs.values())
        metrics[key] = dict(correct=right, refused=abstained, wrong=len(outputs)-right-abstained)
    return {"metrics": metrics, "n": len(truth), "numeric_bytes": dict(memory),
            "rank_sum": dict(ranks), "max_fit_rms": residual,
            "seconds": {k: round(v, 7) for k, v in elapsed.items()},
            "umk": dict(zip(("before", "after", "expanded_rank"),
                            np.mean(frames, axis=0).tolist())),
            "hidden_digest": digest(sorted(truth.items())),
            "response_digest": digest(outputs)}


def audit(split, laws):
    full = split.visible.revise(add=split.hidden)
    cases = split.hidden
    def results(world, rules=laws):
        return [read(world, rules, f.scope, f.subject) for f in cases]
    baseline = results(full)
    assert all(a.values == (f.obj,) and a.status == "supported"
               for f, a in zip(cases, baseline))
    swapped = [replace(law, path=law.path[::-1]) for law in laws]
    # Define distinguishability by independent table composition, before auditing.
    def distinguishable(f):
        mode = full.lookup(f.scope, f.subject, "mode")[0].obj
        p, q = ("b", "a") if mode == "day" else ("a", "b")
        mid = full.lookup(f.scope, f.subject, p)[0].obj
        return full.lookup(f.scope, mid, q)[0].obj != f.obj
    diff = {i for i, f in enumerate(cases) if distinguishable(f)}
    # Sparse perturbations in otherwise unmodified maps.
    changed = set(sorted(diff)[::9])
    heads = [cases[i] for i in sorted(changed)]
    flags = [full.lookup(f.scope, f.subject, "mode")[0] for f in heads]
    def other(f):
        names = split.vocab[f.scope]
        return names[(names.index(f.obj) + 1) % len(names)]
    def edit(fs, transform=None):
        return full.revise(retract=[f.key for f in fs],
                           add=[] if transform is None else [transform(f) for f in fs])
    bad_head = edit(heads, lambda f: replace(f, obj=other(f)))
    bad_mode = edit(flags, lambda f: replace(f, obj=FLAGS[1 - FLAGS.index(f.obj)]))
    copy = edit(heads, lambda f: replace(f, source=f.scope + "/a"))
    def summarize(rows, modified, expected):
        events = {i for i, a in enumerate(rows) if a.status == expected}
        def signature(a):
            return a.status, a.values, tuple((t.law.key, t.status, t.premises, t.observed)
                                             for t in a.traces)
        protected = set(range(len(cases))) - modified
        return dict(expected=expected, targets=len(modified), detected=len(events & modified),
                    unexpected=len(events - modified), protected=len(protected),
                    protected_content_unchanged=sum(signature(rows[i]) == signature(baseline[i])
                                                    for i in protected),
                    statuses=dict(Counter(a.status for a in rows)))
    wrong_law = results(full, swapped)
    # The law's definition changes, so protected content compares answer and
    # evidence separately. Equal endpoints need not have identical paths.
    by_case = {"clean": summarize(baseline, set(), "collision"),
               "bad_law": summarize(wrong_law, diff, "collision"),
               "bad_head": summarize(results(bad_head), changed, "collision"),
               "bad_mode": summarize(results(bad_mode), changed, "collision"),
               "missing_guard": summarize(results(edit(flags)), changed, "unknown"),
               "missing_head": summarize(results(edit(heads)), changed, "inferred"),
               "shared_source": summarize(results(copy), changed, "dependent_match")}
    by_case["bad_law"]["protected_value_unchanged"] = sum(
        a.values == b.values for i, (a, b) in enumerate(zip(wrong_law, baseline)) if i not in diff)
    recovered = bad_head.revise(retract=[f.key for f in heads], add=heads)
    restored = results(recovered)
    focus = [t for a in wrong_law for t in a.traces if t.status == "collision"
             and t.law.key == laws[0].key]
    one = diagnose(focus[:1], include_sources=False)
    shared = diagnose(focus, include_sources=False)
    assert len(one.alternatives) > 1 and shared.alternatives == (("law:" + laws[0].key,),)
    journal = Journal()
    first = heads[0]
    event = journal.review(bad_head, laws, first.scope, first.subject)
    fixed = journal.replay(event.key, recovered)
    assert event.answer.status == "collision" and fixed.answer.status == "supported"
    return {"panels": by_case, "law_unchanged_endpoint": len(cases)-len(diff),
            "diagnosis": {"single": asdict(one), "shared": asdict(shared),
                          "shared_conflicts": len(focus)},
            "restored_snapshot": recovered.version == full.version,
            "restored_answers": sum(a == b for a, b in zip(restored, baseline)),
            "full_snapshot": full.version}, journal.jsonl()


def run(n, seed):
    split = generate(n, seed)
    choices = learn(split, seed)
    laws = tuple(s.law for s in choices)
    if not all(laws):
        raise RuntimeError(f"discovery failed: {choices}")
    result = test_geometry(split, laws, seed)
    checks, journal = audit(split, laws)
    m = result["metrics"]
    passed = (m["dual128"]["correct"] >= .99*result["n"] and
              not m["dual128_accepted"]["wrong"] and
              m["dual128_accepted"]["correct"] >= .99*result["n"] and
              m["graph"]["correct"] == result["n"] and
              checks["restored_snapshot"] and checks["restored_answers"] == result["n"] and
              all(p["targets"] == p["detected"] and not p["unexpected"]
                  and (p["protected_content_unchanged"] == p["protected"] if key != "bad_law"
                       else p["protected_value_unchanged"] == p["protected"])
                  for key, p in checks["panels"].items()))
    return dict(seed=seed, links=n, passed=passed, visible=split.visible.version,
                laws=[asdict(c) for c in choices], geometry=result, audit=checks), journal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    for size in SIZES:
        for seed in SEEDS:
            row, journal = run(size, seed)
            if size == SIZES[0] and seed == SEEDS[0]:
                (args.out / "review.jsonl").write_text(journal, encoding="utf-8")
            print(size, seed, row["passed"], row["geometry"]["metrics"]["dual128"], flush=True)
            records.append(row)
    report = {"python": platform.python_version(), "numpy": np.__version__, "runs": records}
    (args.out / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not all(row["passed"] for row in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
