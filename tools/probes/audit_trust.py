"""Independently replay named replies, Bayesian selection, memory and Flat outputs."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations, zip_longest
import json
from math import factorial
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.probes import audit_active as prior
from tools.probes.audit_successor import require, source_digest

prev = prior.prev
REPORT = ROOT / "reports/research/source_trust"
BASE = "fa669c8849c2f62e8eb59aba03cb208f82e0d4d7"
PUBLISHED = {
    71: "185b1b668d227fb39eac3276e239459c7fac90e15cb50a5c61951bd88c6fc073",
    83: "97be60338affef8903fa586cace0e678a28579569dc7dc460e4423d0bd3b5934",
}
PINS = prior.PUBLISHED
MODES = ("clean", "two", "invert", "twin", "collude", "coin", "silent")
ROLL = ("two/A", "two/B", "invert/A", "invert/B")
SOURCES = ("a", "b", "c")


def reference(cfg):
    raw = (prior.REPORT/f"seed{cfg['seed']}"/"trace.jsonl").read_bytes()
    require(sha256(raw).hexdigest() == PINS[cfg["seed"]], "Published trace drift")
    old = json.loads(raw.splitlines()[0])
    cases, before, empty, passive = prior.reference(old)
    for k in old.keys() - {"base", "fixed", "initial", "learning_sha", "source", "versions"}:
        require(cfg[k] == old[k], f"Configuration drift {k}")
    files = old["source"]["files"] | {
        "tools/probes/trust_ab.py": sha256((ROOT/"tools/probes/trust_ab.py").read_bytes()).hexdigest()}
    require(cfg["source"]["files"] == files, "Live source drift")
    return cases, before, empty, passive


def response(mode, q, source, truth, seed, links):
    if mode == "silent":
        return None
    if mode == "coin":
        return bool(random.Random(seed*1000 + q["turn"]).getrandbits(1))
    flip = (mode == "two" and q["turn"] in {7, 10}) or (mode == "invert" and source == "a")
    if mode == "collude" or (mode == "twin" and source == "a"):
        flip = sum(q[k] in links for k in ("left", "right")) == 1
    return not truth if flip else truth


def inventory(rows, masks, terms, by_head):
    """Use token equality, not the learner's projections or compiled masks."""
    groups = {False: [], True: []}
    for _, ids in sorted(by_head.items()):
        for i, j in combinations([i for i in ids if i not in terms], 2):
            equal = rows[i]["ids"][-1] == rows[j]["ids"][-1]
            groups[equal].append((i, j, equal))
    controls = [p for pair in zip_longest(groups[False], groups[True]) for p in pair if p]
    tests = prior.partitions(rows, masks, terms, by_head, False)
    outcomes = np.array([[m in yes for m in masks] for _, _, _, yes in tests], dtype=float)
    return controls, [(i, j) for _, i, j, _ in tests], outcomes


def posterior(checks, successes, counts):
    """Factorial ratios for the beta integrals, independent of the runtime's lgamma."""
    products, probabilities = [], []
    for j, s in enumerate(SOURCES):
        good, bad = checks.get(s, []).count(True), checks.get(s, []).count(False)
        n = counts[j]
        likelihood = [factorial(good+k)*factorial(bad+n-k) for k in range(n+1)]
        products.append(np.array([x/max(likelihood) for x in likelihood])[successes[j]])
        probabilities.append((good+1+successes[j])/(good+bad+2+n))
    distributions = []
    for omitted in (None, 0, 1, 2):
        prob = np.prod([v for i, v in enumerate(products) if i != omitted], axis=0)
        distributions.append(prob/prob.sum())
    table = np.stack(distributions)
    top = int(table[0].argmax())
    stable = all(p[top] > np.delete(p, top).max()+1e-12 for p in table)
    summary = dict(winner=top, probability=round(float(table[0, top]), 10),
                   without=[round(float(p[top]), 10) for p in table[1:]], stable=stable,
                   reliability={s: round(float(np.sum(table[0]*probs)), 10)
                                for s, probs in zip(SOURCES, probabilities, strict=True)})
    return table, probabilities, summary, stable and table[0, top] >= .99


def entropy(p):
    return -(p*np.log2(p) + (1-p)*np.log2(1-p))


def select(checks, misses, tried, used, weights, rates, inv):
    controls, pairs, matrix = inv
    possibilities = []
    for j, s in enumerate(SOURCES):
        if misses[s] >= 2:
            continue
        ev = checks.get(s, [])
        need = 2+len(used[s])//6
        if ev and ev.count(True) == ev.count(False):
            need = max(need, 4)
        if tried[s] < min(need, len(controls)):
            k = tried[s]
            return s, k, controls[k][:2], "control", None, None
        if not ev:
            continue
        # Independently integrate the yes probability for every candidate,
        # including a separate contribution for worlds predicting no.
        w = np.delete(weights, j+1, axis=0)
        x = matrix @ (w*rates[j]).T + (1-matrix) @ (w*(1-rates[j])).T
        bits = np.mean(entropy(x) - (w @ entropy(rates[j]))[None, :], axis=1)
        for k, pair in enumerate(pairs):
            merit = round(float(bits[k])/(len(used[s])+3), 10)
            if k not in used[s] and merit > 0:
                kind = "cross_check" if any(k in a for a in used.values()) else "ask"
                possibilities.append((s, k, pair, kind, round(float(bits[k]), 10), merit))
    return max(possibilities, key=lambda x: x[-1], default=None)


def check_session(trial, rows, links, log, masks, keys, terms, by_head, *, feedback=None):
    stage, seed = trial["stage"], trial["seed"]
    mode, arm = stage.split("/")
    batch, = trial["batches"]
    require(len(masks) == 924 and batch["initial"] == 924 and batch["budget"] == 42,
            "Budget or initial pool")
    if arm == "A" and feedback is None:
        require(trial["trust"] is None, "Baseline has a trust profile")

        def respondent(q, truth):
            speaker = SOURCES[(q["turn"]-1) % 3]
            same = response(mode, q, speaker, truth, seed, links)
            log.append([stage, q["turn"], speaker, q["kind"], q["left"], q["right"],
                        truth, same, None, None, None, None, q["text"]])
            return same
        return prior.verify_dialogue(trial, rows, links, [], masks, keys, terms, by_head,
                                     protocol=("robust", 42), respondent=respondent)

    require(batch["policy"] == "trust" and batch["sources"] == list(SOURCES), "Wrong sources")
    # Match the lexicographic order of the sign tuples for the reported winner index.
    masks = sorted(masks, key=lambda m: tuple((m >> k) & 1 for k in range(len(keys))))
    inv = inventory(rows, masks, terms, by_head)
    successes = np.zeros((3, len(masks)), dtype=int)
    counts, tried, misses = Counter(), Counter(), Counter()
    checks, used = {}, {s: set() for s in SOURCES}
    history = iter(batch["history"])
    for turn in range(43):
        w, rates, stats, confirmed = posterior(checks, successes, counts)
        if confirmed or turn == 42:
            stop = "confirmed" if confirmed else "budget"
            break
        choice = select(checks, misses, tried, used, w, rates, inv)
        if choice is None:
            stop = "no_informative_question"
            break
        s, index, (i, j), action, gain, priority = choice
        units = trial["units"]
        text = f'Do “{units[i-1][:-1]}” and “{units[j-1][:-1]}” describe the same outcome?'
        q = dict(turn=turn+1, source=s, action=action, left=i, right=j, text=text,
                 index=index, gain=gain, priority=priority)
        item = next(history, None)
        require(item and item["question"] == q, f"Question selection drift {stage} {turn+1}")
        truth = rows[links.get(i, i)]["ids"][-1] == rows[links.get(j, j)]["ids"][-1]
        same = feedback(q, truth) if feedback else response(mode, q, s, truth, seed, links)
        correct = None
        if same is None:
            misses[s] += 1
        if action == "control":
            tried[s] += 1
            if same is not None:
                correct = truth == same
                checks[s] = (checks.pop(s, [])+[correct])[-16:]
        else:
            used[s].add(index)
            if same is not None:
                k = SOURCES.index(s)
                successes[k] += inv[-1][index] == same
                counts[k] += 1
        require(item["same"] is same and item["verified"] is correct, "Incorrect source reply")
        log.append([stage, turn+1, s, action, i, j, truth, same, gain, priority,
                    stats["reliability"][s], stats["probability"], text])
    require(next(history, None) is None and batch["stop"] == stop and
            batch["deferred"] == (not confirmed), "Stop rule drift")
    require(stats == batch["posterior"], "Trust posterior drift")
    expected = dict(version=1, rows=[[s, evidence] for s, evidence in checks.items()]) if checks else None
    require(trial["trust"] == expected, "Unverified trust credit")
    return [masks[stats["winner"]]] if confirmed else masks


def audit(directory, assets=None):
    raw = (directory/"trace.jsonl").read_bytes()
    learned = (directory/"learning.jsonl").read_bytes()
    cfg, *events, end = map(json.loads, raw.splitlines())
    seed = cfg["seed"]
    require(cfg["base"] == BASE and seed in PINS and
            sha256(learned).hexdigest() == cfg["learning_sha"], "Experiment identity")
    require(end["kind"] == "end" and end["restored"] == cfg["initial"] and
            end["release_permitted"] is False and
            end["swr_skipped_reason"] == "read_only_free_generation_no_sleep_requested",
            "Rollback failed")
    cases, before, empty, passive = reference(cfg)
    _, units, pairs = next(prev.data.corpus(seed))
    vocab = prev.vocabulary(seed)
    reader = vec = sensory = None
    if assets:
        import torch
        reader, vec = prev.ep.replay(cfg, cases, {"A": before, "B": before}, assets)
        axes = torch.tensor(cfg["basis"], dtype=torch.float64)
        sensory = (reader, vec, axes, torch.tensor(cfg["context"], dtype=torch.float64))
        a, b = [axes @ vec(i) for i in vocab[-1].values()]
        require(float(torch.cosine_similarity(a, b, dim=0)) < -.9, "Not a binary axis")
    records = list(map(json.loads, learned.splitlines()))
    require([t["stage"] for t in records] == [m+"/"+a for m in MODES for a in "AB"]
            and all(t["seed"] == seed for t in records), "Training order drift")
    trials, active, learning, details, questions = {}, {}, {}, [], []
    for trial in records:
        stage = trial["stage"]
        trials[stage] = trial
        rows = prev.observations(trial, units, vocab, sensory)
        require(trial["events"] == passive["events"], "Sensory drift")
        for key in ("memory", "trust"):
            require(prev.memory_digest(trial[key]) == trial[key+"_sha"], "State fingerprint")
        log = []

        def verify(masks, keys, terms, by_head):
            return check_session(trial, rows, pairs, log, masks, keys, terms, by_head)

        active[stage], batch = prev.check_prediction(trial, rows, vocab, verify)
        scores, detail = prev.score(units, pairs, batch)
        report, = trial["batches"]
        learning[stage] = dict(**scores, units=len(units), active=len(active[stage]),
                               stop=report["stop"], questions=len(log),
                               actions=dict(Counter(r[3] for r in log)),
                               respondents=dict(Counter(r[2] for r in log)),
                               flips=sum(r[7] is not None and r[6] != r[7] for r in log),
                               refused=sum(r[7] is None for r in log),
                               status=batch["status"], survivors=batch["survivors"],
                               posterior=report.get("posterior"), trust=trial["trust"],
                               memory_sha=trial["memory_sha"], trust_sha=trial["trust_sha"],
                               inputs=dict(Counter(r["status"] for r in trial["events"])))
        details.extend([[stage, *d] for d in detail])
        questions.extend(log)
    ticks, checks, answers, metrics = prev.ep.check_rollouts(
        cfg, events, end, ROLL, cases, before, trials, active, reader=reader, vec=vec, identical=())
    responses = {}
    for e in events:
        if e["kind"] == "free":
            r, stage = e["row"], e["stage"]
            key = trials[stage]["memory_sha"], r["case_id"]
            require(responses.setdefault(key, r) == r, "Equal memories gave different responses")
            if not active[stage]:
                require(r == empty[r["case_id"]], "Empty-memory response drift")
    # The only exception to a live runtime match is an exact published trace.
    require(sha256(raw).hexdigest() == PUBLISHED[seed] or
            cfg["source"]["runtime_source_sha256"] == source_digest(), "Live source drift")
    summary = dict(seed=seed, trace_sha256=sha256(raw).hexdigest(), learning_sha256=cfg["learning_sha"],
                   previous=PINS[seed], learning=learning, metrics=metrics, answers=len(answers),
                   ticks=ticks, signed_checks=checks, restored=end["restored"], projector=cfg["projector"])
    return {"summary.json": json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)+"\n",
            "questions.csv": prev.ep.table(
                "stage turn source action left right truth reply gain_bits priority "
                "prior_accuracy top_before text", questions),
            "candidates.csv": prev.ep.table("stage claim fact expected_sign sign size covered candidates "
                                            "claim_text fact_text", details),
            "answers.csv": prev.ep.table("stage case family prompt expected output decision_ids finish "
                                         "exact_eos target_lag selected_lag ticks", answers)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("directories", type=Path, nargs="*")
    args = parser.parse_args()
    for d in args.directories or [REPORT/f"seed{s}" for s in PINS]:
        files = audit(d, args.assets)
        summary = json.loads(files["summary.json"])
        if not args.directories:
            require(d.name == f"seed{summary['seed']}", "Seed directory mismatch")
        for name, value in files.items():
            dest = d/name
            if args.write:
                with dest.open("x", encoding="utf-8", newline="") as out:
                    out.write(value)
            else:
                require(dest.read_bytes() == value.encode(), f"Derived evidence drift {name}")
        print(d.name, summary["answers"], "answers", summary["ticks"], "ticks",
              summary["signed_checks"], "signed checks")
        for stage, r in summary["learning"].items():
            print(stage, r["survivors"], "hypotheses,", r["correct"], "correct signs,",
                  r["exact"], "exact links, EOS", summary["metrics"].get(stage, {}).get("exact_eos"))


if __name__ == "__main__":
    main()
