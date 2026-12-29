"""Rebuild questions, outcomes, consensus, operator writes and Flat readout independently."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.probes import audit_predictive as prev
from tools.probes.audit_successor import require, source_digest

REPORT = ROOT / "reports/research/active_clarification"
BASE = "6e4be5edfeb37575b651c113ff01f56b55d45b15"
PUBLISHED = {
    71: "b7fe5af4d5f3e431e47e7d1464dca5d6957caccd087de0e4e28eb130fba2ce1c",
    83: "562a7b0bbce24ced31da86c409c4d6acbd9ae6912d3f155e58c5c417226c16f6",
}
PINS = {
    71: "5045666501e789ad0d7ebac693f3cee47e2d06bf90af36b73135ae1c38bd9540",
    83: "cc55873e9ccc6b85093a37f94ff49c24238d947c857bde405afbd140885f7779",
}
ROLL = ("passive", "random10", "direct10", "gain10", "gain11", "twin11", "error", "repair")
ARMS = {
    "random10": ("random", 10), "direct10": ("direct", 10),
    "gain10": ("gain", 10), "gain11": ("gain", 11), "twin11": ("gain", 11),
    "silent": ("gain", 11), "error": ("gain", 11),
    "repair": ("robust", 15), "robust": ("robust", 15),
}


def reference(cfg):
    seed = cfg["seed"]
    path = prev.REPORT / f"seed{seed}"
    raw = (path/"trace.jsonl").read_bytes()
    learned = (path/"learning.jsonl").read_bytes()
    require(sha256(raw).hexdigest() == prev.PUBLISHED[seed] and
            sha256(learned).hexdigest() == PINS[seed], "Historical evidence changed")
    old = json.loads(raw.splitlines()[0])
    cases, before, empty = prev.reference(old)
    for k in old.keys() - {"base", "fixed", "initial", "learning_sha", "source", "versions"}:
        require(cfg[k] == old[k], f"Configuration drift {k}")
    files = old["source"]["files"] | {
        "tools/probes/active_ab.py": sha256((ROOT/"tools/probes/active_ab.py").read_bytes()).hexdigest()}
    require(cfg["source"]["files"] == files, "Live source drift")
    passive = next(t for t in map(json.loads, learned.splitlines()) if t["stage"] == "old/B")
    return cases, before, empty, dict(passive, stage="passive")


def partitions(rows, masks, terms, by_head, direct):
    """Use sets of integer sign assignments and observed token equality."""
    candidates = []
    for ids in by_head.values():
        claims = [i for i in ids if i in terms]
        ref = next(i for i in ids if i not in terms)
        candidates.extend((False, i, ref) for i in claims)
        if not direct:
            candidates.extend((True, i, j) for i, j in combinations(claims, 2))
    distinct = {}
    universe = frozenset(masks)
    for compare, i, j in sorted(candidates):
        equal = rows[i]["ids"][-1] == rows[j]["ids"][-1]
        left = 1 << terms[i]
        right = (1 << terms[j]) if compare else None
        yes = frozenset(m for m in masks if
                        (bool(m & left) == (bool(m & right) if right else True)) == equal)
        if yes and yes != universe:
            distinct.setdefault(frozenset((yes, universe-yes)), (compare, i, j, yes))
    return list(distinct.values())


def verify_dialogue(trial, rows, links, log, masks, keys, terms, by_head, *,
                    protocol=None, respondent=None):
    stage, seed, units = trial["stage"], trial["seed"], trial["units"]
    policy, budget = protocol or ARMS[stage]
    batch, = trial["batches"]
    require((batch["initial"], batch["policy"], batch["budget"], batch["seed"])
            == (len(masks), policy, budget, seed), "Policy mismatch")
    candidates = partitions(rows, masks, terms, by_head, policy == "direct")
    live, conflicts = set(masks), set()
    declined = []
    history = iter(batch["history"])
    for turn in range(budget):
        if len(live) == 1:
            break
        options, seen = [], set()
        k = budget-turn
        for compare, i, j, resp in candidates:
            yes, no = live & resp, live - resp
            if not yes or not no or frozenset(yes) in seen:
                continue
            if any(live & d in (yes, no) for d in declined):
                continue
            seen.update((frozenset(yes), frozenset(no)))
            a, b = len(yes), len(no)
            if policy == "robust":
                # Matching clean worlds can still err on any of k-1 turns.
                # A new disagreement consumes the only allowed error.
                a = len(yes-conflicts)*k + len(yes & conflicts) + len(no-conflicts)
                b = len(no-conflicts)*k + len(no & conflicts) + len(yes-conflicts)
            rank = (abs(a-b), abs(len(yes)-len(no)))
            options.append((rank, compare, i, j, resp, a, b))
        require(options, "Unexpected exhaustion of questions")
        best = min(options, key=lambda x: x[0])
        choice = random.Random(seed+turn).choice(options) if policy == "random" else best
        _, compare, i, j, resp, a, b = choice
        n = len(live & resp)
        p = n/len(live)
        prompt = f'Do “{units[i-1][:-1]}” and “{units[j-1][:-1]}” describe the same outcome?'
        q = dict(turn=turn+1, left=i, right=j, kind="compare" if compare else "verify",
                 yes=n, no=len(live)-n, choices=len(options), text=prompt,
                 best_minority=(len(live)-best[0][1])//2,
                 bits=-p*math.log2(p)-(1-p)*math.log2(1-p))
        if policy == "robust":
            q.update(volume_yes=a, volume_no=b, best_volume_minority=min(best[-2:]))
        actual = next(history, None)
        require(actual and actual["question"] == q, "Selection or question drift")
        # Only after checking the chosen question consult the evaluation world.
        truth = rows[links[i]]["ids"][-1] == rows[links.get(j, j)]["ids"][-1]
        reply = truth
        if stage == "silent":
            reply = None
        if stage in ("error", "repair") and not turn:
            reply = not truth
        if respondent is not None:
            reply = respondent(q, truth)
        require(actual["same"] is reply, "Oracle drift")
        if reply is None:
            declined.append(resp)
        else:
            mismatch = live - resp if reply else live & resp
            if policy == "robust":
                live -= conflicts & mismatch
                conflicts = (conflicts | mismatch) & live
            else:
                live -= mismatch
        settled = sum(len({(m >> j) & 1 for m in live}) == 1 for j in range(len(keys)))
        expected = dict(question=q, same=reply, remaining=len(live), settled=settled)
        if policy == "robust":
            expected["one_conflict"] = len(conflicts)
        require(actual == expected, "Posterior drift")
        log.append([stage, turn+1, q["kind"], i, j, q["choices"], n, q["no"], q["bits"],
                    q.get("volume_yes"), q.get("volume_no"), truth, reply, len(live),
                    len(conflicts), settled, prompt])
    require(next(history, None) is None and batch["stop"] ==
            ("resolved" if len(live) == 1 else "budget"), "Stop rule drift")
    return sorted(live)


def audit(directory, assets=None):
    raw = (directory/"trace.jsonl").read_bytes()
    learned = (directory/"learning.jsonl").read_bytes()
    cfg, *events, end = map(json.loads, raw.splitlines())
    seed = cfg["seed"]
    require(cfg["base"] == BASE and seed in PINS and
            sha256(learned).hexdigest() == cfg["learning_sha"], "Experiment identity")
    require(end["kind"] == "end" and end["restored"] == cfg["initial"]
            and end["release_permitted"] is False
            and end["swr_skipped_reason"] == "read_only_free_generation_no_sleep_requested",
            "Rollback failed")
    cases, before, empty, passive = reference(cfg)
    _, units, pairs = next(prev.data.corpus(seed))
    twins = prev.witnesses(units, pairs)
    require((prev.REPORT/f"seed{seed}"/"witnesses.csv").read_bytes() == twins.encode(),
            "Alternate world changed")
    other = {int(r["claim"]): int(r["alternative_fact"]) for r in csv.DictReader(twins.splitlines())}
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
    require([t["stage"] for t in records] == ["passive", *ARMS] and
            all(t["seed"] == seed for t in records), "Training order drift")
    require(records[0] == passive, "Published passive reproduction drift")
    trials, active, learning, details, questions = {}, {}, {}, [], []
    for trial in records:
        stage = trial["stage"]
        trials[stage] = trial
        rows = prev.observations(trial, units, vocab, sensory)
        require(trial["events"] == passive["events"], "Sensory drift")
        require(prev.memory_digest(trial["memory"]) == trial["memory_sha"], "Memory fingerprint")
        links = other if stage == "twin11" else pairs

        def verify(masks, keys, terms, by_head):
            return verify_dialogue(trial, rows, links, questions, masks, keys, terms, by_head)

        active[stage], batch = prev.check_prediction(
            trial, rows, vocab, verify if stage != "passive" else None)
        scores, detail = prev.score(units, links, batch)
        original, _ = prev.score(units, pairs, batch)
        hist = trial["batches"][0].get("history", [])
        learning[stage] = dict(**scores, units=len(units), active=len(active[stage]),
                               against_fixed_world=original["correct"], questions=len(hist),
                               comparisons=sum(t["question"]["kind"] == "compare" for t in hist),
                               replies=sum(t["same"] is not None for t in hist),
                               status=batch["status"], survivors=batch["survivors"],
                               tested=batch["tested"], memory_sha=trial["memory_sha"],
                               inputs=dict(Counter(r["status"] for r in trial["events"])))
        details.extend([[stage, *d] for d in detail])
    ticks, checks, answers, metrics = prev.ep.check_rollouts(
        cfg, events, end, ROLL, cases, before, trials, active, reader=reader, vec=vec, identical=())
    responses = {}
    for e in events:
        if e["kind"] != "free":
            continue
        r, stage = e["row"], e["stage"]
        if stage == "passive":
            require(r == empty[r["case_id"]], "Published empty-memory response changed")
        key = (trials[stage]["memory_sha"], r["case_id"])
        require(responses.setdefault(key, r) == r, "Equal memories gave different responses")
    # Only the exact published trace may predate the current runtime.
    require(sha256(raw).hexdigest() == PUBLISHED[seed] or
            cfg["source"]["runtime_source_sha256"] == source_digest(), "Live source drift")
    summary = dict(seed=seed, trace_sha256=sha256(raw).hexdigest(), learning_sha256=cfg["learning_sha"],
                   previous=prev.PUBLISHED[seed], learning=learning, metrics=metrics, answers=len(answers),
                   ticks=ticks, signed_checks=checks, restored=end["restored"], projector=cfg["projector"])
    return {"summary.json": json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)+"\n",
            "questions.csv": prev.ep.table(
                "stage turn kind left right choices yes no truth_bits volume_yes volume_no "
                "oracle reply remaining one_conflict settled text", questions),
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
