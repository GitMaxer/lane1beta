"""Replay the environment, decisions and readout without using the online learner."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.probes import audit_dependence as prior
from tools.probes.audit_active import partitions
from tools.probes.audit_successor import require, source_digest

prev = prior.prev
BASE = "63442c4d8228f5d4f64b7b4f1ae74b7fbc479542"
REPORT = ROOT / "reports/research/counterfactual"
WORLDS = {
    71: "e11a19185dada094f7ffb5b8d6dca890ef1359b9bcba49b41128dc1cf84c3a8c",
    83: "6a3d59561f48c3be75dd43c3f48e4842c853fbb5797ae3c154f15813132b2b53",
}
MODES = ("clean", "poison", "abstain", "glitch", "missing", "spoof")
STAGES = [m+"/"+a for m in MODES for a in "ARB"] + ["poison/S", "poison/E"]
ROLL = ("poison/A", "poison/R", "poison/B")


def archive(seed):
    raw = (prior.REPORT/f"seed{seed}"/"worlds.csv").read_bytes()
    require(sha256(raw).hexdigest() == WORLDS[seed], "Historical sweep changed")
    return [r for r in csv.DictReader(raw.decode().splitlines()) if r["coalition"] == "all"]


def reference(cfg):
    seed = cfg["seed"]
    path = prior.REPORT/f"seed{seed}"
    raw = (path/"trace.jsonl").read_bytes()
    require(sha256(raw).hexdigest() == prior.PUBLISHED[seed], "Historical trace changed")
    old = json.loads(raw.splitlines()[0])
    cases, before, empty, passive, _ = prior.reference(old)
    for k in old.keys() - {"base", "fixed", "initial", "learning_sha", "source", "versions"}:
        require(cfg[k] == old[k], f"Configuration drift {k}")
    files = old["source"]["files"] | {
        "tools/probes/counterfactual_ab.py": sha256((ROOT/"tools/probes/counterfactual_ab.py").read_bytes()).hexdigest()}
    require(cfg["source"]["files"] == files and cfg["source"]["runtime_source_sha256"]
            == source_digest(), "Live source drift")
    return cases, before, empty, passive


def inventory(rows, links, masks, keys, terms, by_head):
    masks = sorted(masks, key=lambda m: tuple((m >> k) & 1 for k in range(len(keys))))
    options = partitions(rows, masks, terms, by_head, True)
    truth, = [m for m in masks if all(bool(m & (1 << terms[i])) ==
              (rows[i]["ids"][-1] == rows[j]["ids"][-1]) for i, j in links.items())]
    require(len(masks) == 924 and len(options) == 12, "Unexpected test inventory")
    return masks, options, truth


def report(trial, turn, source, index, options, story, action="report"):
    _, i, j, yes = options[index]
    units = trial["units"]
    text = f'Do “{units[i-1][:-1]}” and “{units[j-1][:-1]}” describe the same outcome?'
    question = dict(turn=turn, action=action, source=source, index=index,
                    left=i, right=j, text=text)
    return question, story in yes


def baseline(trial, mode, batch, masks, options, truth, story):
    seed = trial["seed"]
    history, checked, live, used = [], {}, set(masks), set()
    votes = {s: [] for s in "abc"}
    for index in range(12):
        for s in votes:
            q, bit = report(trial, len(history)+1, s, index, options, story)
            votes[s].append(bit)
            history.append(dict(question=q, same=bit))
    for step in range(3):
        # All three reports agree. Only balance and the seeded tie-break remain.
        scores = {i: min(len(live & yes), len(live-yes))
                  for i, (_, _, _, yes) in enumerate(options) if i not in used}
        ties = [i for i in scores if scores[i] == max(scores.values())]
        idx = random.Random(seed+step).choice(ties)
        used.add(idx)
        q, bit = report(trial, 37+step, "sensor", idx, options,
                        story if mode == "spoof" else truth, "observe")
        if mode == "glitch" and not step:
            bit = not bit
        if mode == "missing":
            bit = None
        else:
            checked[idx] = bit
            yes = options[idx][3]
            live = live & yes if bit else live-yes
        history.append(dict(question=q, same=bit))
    edges, components = prior.graph(votes, checked)
    rank = prior.rank(masks, options, live, components, votes) if checked else None
    accepted = bool(rank and rank["sufficient"])
    stop = "confirmed" if accepted else "weak_evidence" if checked else "budget"
    expected = dict(history=history, checks=len(checked), pairs=edges, groups=components,
                    ranking=rank, deferred=not accepted, stop=stop, policy="grouped",
                    remaining_after_checks=len(live), witness="sensor", seed=seed, initial=924,
                    budget=39, sources=list(votes))
    for k, v in expected.items():
        require(batch[k] == v, f"Baseline drift {k}")
    return [masks[rank["winner"]]] if accepted else masks


def experiment(trial, mode, arm, batch, masks, options, truth, story, keys):
    seed = trial["seed"]
    budget = {"S": 27, "E": 15}.get(arm, 39)
    sources = [] if arm == "E" else list("abc")
    history = []
    for t in range(24 if sources else 0):
        q, bit = report(trial, t+1, sources[t % 3], t//2, options, story)
        history.append(dict(question=q, reply=bit, remaining=924, one_conflict=0))
    ref = masks.index(story) if sources else 0
    programs = [p for n in (2, 3) for p in combinations(range(12), n)]
    if arm == "R":
        random.Random(seed).shuffle(programs)
    # A test reverses the switch when an odd number of its signs are negative.
    codes = {p: sum(1 << i for i in p) for p in programs}

    def reverses(p, world):
        return bool((codes[p] & ~world).bit_count() % 2)

    errors = dict.fromkeys(masks, 0)
    step = 0
    while len(errors) > 1 and len(history) < budget:
        left = budget-len(history)
        if arm == "R":
            p = programs[step]
        else:
            # Score both branches directly for the live assignments.
            fresh = {m for m, n in errors.items() if not n}
            weights = {}
            for program in programs:
                rev = {m for m in errors if reverses(program, m)}
                if 0 < len(rev) < len(errors):
                    other = errors.keys() - rev
                    flip = len(rev) + (left-1)*len(rev & fresh) + len(other & fresh)
                    keep = len(other) + (left-1)*len(other & fresh) + len(rev & fresh)
                    weights[program] = abs(flip-keep), abs(len(rev)-len(other))
            p = min(weights, key=weights.get)
        start = reverses(p, masks[ref])
        q = dict(turn=len(history)+1, action="experiment", source="environment",
                 start=start, operators=[keys[i] for i in p])
        bit = start != reverses(p, story if mode == "spoof" else truth)
        if mode == "glitch" and step == 0:
            bit = not bit
        if mode == "missing":
            bit = None
        else:
            for m in list(errors):
                errors[m] += int((start != reverses(p, m)) != bit)
                if errors[m] > 1:
                    del errors[m]
        history.append(dict(question=q, reply=bit, remaining=len(errors),
                            one_conflict=sum(errors.values())))
        step += 1
    winner = masks.index(next(iter(errors))) if len(errors) == 1 else None
    conflicts = {s: [] for s in sources}
    if winner is not None and sources:
        for item in history[:24]:
            q = item["question"]
            if (masks[winner] in options[q["index"]][3]) != item["reply"]:
                conflicts[q["source"]].append(q["index"])
    expected = dict(history=history, reference=ref, winner=winner, remaining=len(errors),
                    conflicts=conflicts, policy="random" if arm == "R" else "active",
                    seed=seed, initial=924, sources=sources, budget=budget, environment="environment",
                    deferred=winner is None, stop="verified" if winner is not None else "budget")
    for k, v in expected.items():
        require(batch[k] == v, f"Experiment drift {k}")
    return list(errors) if winner is not None else masks


def replay(trial, rows, links, masks, keys, terms, by_head):
    mode, arm = trial["stage"].split("/")
    batch, = trial["batches"]
    masks, options, truth = inventory(rows, links, masks, keys, terms, by_head)
    story = truth if mode == "clean" else masks[3 if mode == "abstain" else 4]
    if arm == "A":
        return baseline(trial, mode, batch, masks, options, truth, story)
    return experiment(trial, mode, arm, batch, masks, options, truth, story, keys)


def audit(directory, assets=None):
    raw = (directory/"trace.jsonl").read_bytes()
    learned = (directory/"learning.jsonl").read_bytes()
    cfg, *events, end = map(json.loads, raw.splitlines())
    seed = cfg["seed"]
    require(cfg["base"] == BASE and seed in WORLDS and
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
    require([t["stage"] for t in records] == STAGES and
            all(t["seed"] == seed for t in records), "Training order drift")
    trials, active, learning, details, actions = {}, {}, {}, [], []
    for trial in records:
        stage = trial["stage"]
        trials[stage] = trial
        mode, arm = stage.split("/")
        rows = prev.observations(trial, units, vocab, sensory)
        require(trial["events"] == passive["events"], "Sensory drift")
        require(prev.memory_digest(trial["memory"]) == trial["memory_sha"], "State fingerprint")

        def verify(masks, keys, terms, by_head):
            return replay(trial, rows, pairs, masks, keys, terms, by_head)

        active[stage], result = prev.check_prediction(trial, rows, vocab, verify)
        scores, detail = prev.score(units, pairs, result)
        batch, = trial["batches"]
        history = batch["history"]
        if arm == "B":
            require(history[:24] == trials[mode+"/R"]["batches"][0]["history"][:24],
                    "Different testimony")
        steps = 0
        for item in history:
            q = item["question"]
            ops = q.get("operators", [])
            steps += len(ops)
            actions.append([stage, q["turn"], q["source"], q["action"], q.get("left"),
                            q.get("right"), q.get("start"), json.dumps(ops), item.get("reply", item.get("same")),
                            item.get("remaining"), item.get("one_conflict"), q.get("text")])
        learning[stage] = dict(**scores, units=len(units), stop=batch["stop"], turns=len(history),
                               commands=steps, active=len(active[stage]), status=batch["status"],
                               actions=dict(Counter(i["question"]["action"] for i in history)),
                               refused=sum(i.get("reply", i.get("same")) is None for i in history),
                               conflicts=batch.get("conflicts"), reference=batch.get("reference"),
                               winner=batch.get("winner"), survivors=batch["survivors"],
                               remaining=batch.get("remaining", batch.get("remaining_after_checks")),
                               inputs=dict(Counter(r["status"] for r in trial["events"])),
                               memory_sha=trial["memory_sha"])
        details.extend([[stage, *d] for d in detail])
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
    summary = dict(seed=seed, trace_sha256=sha256(raw).hexdigest(), learning_sha256=cfg["learning_sha"],
                   previous=prior.PUBLISHED[seed], learning=learning, metrics=metrics, answers=len(answers),
                   ticks=ticks, signed_checks=checks, restored=end["restored"], projector=cfg["projector"])
    return {"summary.json": json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)+"\n",
            "actions.csv": prev.ep.table("stage turn source action left right start operators reply "
                                         "remaining one_conflict text", actions),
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
    for d in args.directories or [REPORT/f"seed{s}" for s in WORLDS]:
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
