"""Evaluate forecasts before feedback. No simulator state crosses into the learner."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..active_causality.model import TOLERANCE
from ..active_causality.monitor import Monitor
from ..active_causality.world import NATIVE
from .automaton import induce
from .comparators import Recent
from .controls import contrast, legacy
from .effects import compatible
from .recovery import Recovery
from .sandbox import CONTROLS, MODES, START, TEST, Stream

DEV = range(7101, 7107)
HELD = range(7201, 7213)


def learn(s, history, audit, horizon=0):
    r = Recovery(
        s.prior, history, controls=CONTROLS, previous=s.previous, horizon=horizon
    )
    return r.review(audit) if r.status == "candidate" else r


def record(scores, method, result, old, target, returning, changed, long):
    label = (
        "skip"
        if result is None
        else "hit"
        if np.linalg.norm(result - target) <= TOLERANCE
        else "wrong"
    )
    scores[f"{method}_{label}"] += 1
    if long:
        scores[f"{method}_long_{label}"] += 1
    if returning:
        scores[f"{method}_return_{label}"] += 1
    if changed and old:
        scores[f"{method}_false_restore"] += 1


def trial(seed, scenario, kind="synthetic", folder=None, *, example=None):
    s = Stream(seed, scenario, kind, folder)
    prior = s.prior
    scores = Counter(worlds=1, initial_pairs=len(s.previous))
    if prior.status != "verified":
        scores["no_prior_" + prior.status] += 1
        scores["unavailable"] += TEST
        return scores
    watch = Monitor((prior,), previous=s.previous)
    history, audit = s.calibrate(watch)
    scores["pairs"] = START + TEST
    scores["calibration_commands"] = sum(len(t.actions) for t in history + audit)
    scores["missing_calibration"] = sum(
        t.receipt.estimate()[0] is None for t in history + audit
    )
    model = learn(s, history, audit)
    scores["status_" + model.status] += 1
    scores["search_nodes"] = model.induction.nodes
    scores["bank_" + str(len(model.bank))] += 1
    scores["states_" + str(model.states)] += 1
    scores["graphs"] = len(model.induction.models)
    ablations = {}
    forks = np.random.default_rng(seed + 301)
    if scenario == "alias":
        for length in (24, 48, 96):
            small = learn(s, history[-length:], audit)
            scores[f"window{length}_" + small.status] += 1
            ablations[f"window{length}"] = small
        order = np.random.default_rng(seed + 291).permutation(len(history))
        scrambled = [
            replace(t, actions=history[i].actions)
            for t, i in zip(history, order, strict=True)
        ]
        shuffled = learn(s, scrambled, audit)
        scores["shuffled_" + shuffled.status] += 1
        limited = induce(model.trace, CONTROLS, len(model.bank), limit=len(model.bank))
        scores["limited_" + limited.status] += 1
    diagnostic = learn(s, history, audit) if scenario == "shock" else None
    trace = list(model.trace)
    for t in audit:
        r = t.receipt
        trace.append(
            (t.actions, compatible(model.bank, r.request.state, r.estimate()[0]))
        )
    recent = Recent(trace, CONTROLS, len(model.bank))
    if example is not None:
        example.update(
            seed=seed,
            status=model.status,
            ranks=[law.rank for law in model.bank],
            audit_counts=model.review_counts,
            graphs=[vars(m) for m in model.induction.models],
            after_review=sorted(model.possibilities),
            first_steps=[],
        )
    # The first row in the test set has no previous *test* row.
    prev = None
    awaiting = None
    for j in range(TEST):
        i = START + j
        start = s.state
        t = s.next(i)
        q, actions = t.request, t.actions
        if scenario == "alias":
            contrast(s, start, forks, q, model, recent, scores)
        pred = {
            "frozen": prior.predict(q.state, q.condition),
            "monitor": watch.predict(q),
        }
        choices = {"frozen": 0, "monitor": 0}
        for name, effect in recent.predict(actions).items():
            choices[name] = effect
            pred[name] = model.bank[effect].apply(q.state)
        pred["history"] = model.predict(actions, q)
        choices["history"] = model.last_effect
        if diagnostic is not None:
            pred["active"] = diagnostic.predict(actions, q)
            choices["active"] = diagnostic.last_effect

        for name, small in ablations.items():
            pred[name] = small.predict(actions, q)
            choices[name] = small.last_effect

        # Scoring from the private clean outcome, including on sensor dropouts.
        scores["test"] += 1
        scores["test_commands"] += len(actions)
        changed = t.effect != "spin"
        returning = not changed and prev not in (None, "spin")
        scores["changed"] += int(changed)
        scores["returns"] += int(returning)
        long = j >= TEST // 2
        scores["long"] += int(long)
        for name, result in pred.items():
            if returning and choices[name] == 0 and result is not None:
                scores[name + "_restored"] += 1
            record(
                scores,
                name,
                result,
                choices[name] == 0 and result is not None,
                t.target,
                returning,
                changed,
                long,
            )
        if t.shock:
            scores["shocks"] += 1
            if awaiting is not None:
                scores["censored"] += 1
            awaiting = j
        if (
            awaiting is not None
            and j > awaiting
            and (
                pred["history"] is not None
                and np.linalg.norm(pred["history"] - t.target) <= TOLERANCE
            )
        ):
            scores["next_correct_lag"] += j - awaiting
            scores["next_correct"] += 1
            awaiting = None

        # No outcome has been consumed by a policy before this line.
        r = s.receipt(t, i)
        y, discord = r.estimate()
        scores["disputes"] += int(discord)
        scores["missing"] += int(y is None)
        recent.observe(compatible(model.bank, q.state, y))
        watch.observe(r)
        if watch.pending is not None:
            watch.observe(s.receipt(t, i, repeat=True))
        for small in ablations.values():
            small.observe(r)
        event = model.observe(r)
        scores["event_" + event] += 1
        if diagnostic is not None:
            diagnostic.observe(r)
            plan = diagnostic.diagnostic(q)
            if plan is not None:
                status = s.diagnose(diagnostic, q, i, plan)
                scores["probe_" + status] += 1
                scores["probe_pairs"] += 1
                scores["probe_commands"] += len(plan.forward) + len(plan.back)
        if example is not None and j < 16:
            example["first_steps"].append(
                {
                    "step": j,
                    "commands": actions,
                    "forecast": choices["history"],
                    "feedback": event,
                    "after_observation": sorted(model.possibilities),
                    "effect_after_scoring": t.effect,
                    "returned": returning,
                }
            )
        prev = t.effect
    scores["censored"] += int(awaiting is not None)
    scores["monitor_extra"] = len(watch.journal) - START - TEST
    scores["end_" + model.status] += 1
    return scores


def group(seeds, kind="synthetic", folder=None):
    result = {}
    for scenario in MODES if kind == "synthetic" else ("alias", "four"):
        rows = [trial(seed, scenario, kind, folder) for seed in seeds]
        totals = Counter()
        for row in rows:
            totals.update(row)
        keys = sorted(totals)
        result[scenario] = {
            "totals": dict(totals),
            "fields": keys,
            "runs": {
                str(seed): [row[k] for k in keys]
                for seed, row in zip(seeds, rows, strict=True)
            },
        }
    return result


def prune_trial(seed, scenario):
    s = Stream(seed, scenario)
    history, audit = s.calibrate()
    basic, indexed = [learn(s, history, audit, h) for h in (0, 6)]
    scores = Counter()
    policies = {"basic": basic, "indexed": indexed}
    for name, r in policies.items():
        scores[name + "_" + r.status] += 1
        scores[name + "_nodes"] += r.induction.nodes
    if (
        basic.status == "verified"
        and basic.induction.models != indexed.induction.models
    ):
        raise AssertionError("different full solutions")
    for i in range(START, START + TEST):
        t = s.next(i)
        predictions = {
            name: r.predict(t.actions, t.request) for name, r in policies.items()
        }
        outcome = s.receipt(t, i)
        for name, y in predictions.items():
            label = (
                "skip"
                if y is None
                else "hit"
                if np.linalg.norm(y - t.target) <= TOLERANCE
                else "wrong"
            )
            scores[name + "_" + label] += 1
            policies[name].observe(outcome)
    return dict(scores)


def pruning():
    result = {}
    for name, scenario, seeds in (
        ("held", "four", HELD),
        ("fresh", "four", range(7301, 7313)),
        ("repeat", "four", range(7401, 7413)),
        ("random", "iid", range(7301, 7313)),
    ):
        rows = {str(seed): prune_trial(seed, scenario) for seed in seeds}
        total = Counter()
        for row in rows.values():
            total.update(row)
        result[name] = {"runs": rows, "totals": dict(total)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--dev-only", action="store_true")
    parser.add_argument("--demo", type=int)
    args = parser.parse_args()
    if args.demo is not None:
        example = {}
        trial(args.demo, "alias", example=example)
        print(json.dumps(example, indent=2))
        return
    results = {"dev": group(DEV)}
    if not args.dev_only:
        results["held"] = group(HELD)
        results["legacy"] = legacy()
        results["pruning"] = pruning()
        if args.native:
            for kind in ("events", "pooled"):
                results[kind] = group(NATIVE, kind, args.native)
    if args.check:
        expected = json.loads(Path(__file__).with_name("results.json").read_text())
        if any(data != expected[k] for k, data in results.items()):
            raise SystemExit("history replay differs")
        print("Exact replay:", ", ".join(results))
    else:
        print(json.dumps(results, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
