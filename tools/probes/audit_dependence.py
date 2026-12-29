"""Independent replay of shared errors, exact family scores, writes and native outputs."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from math import factorial, lcm
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.probes import audit_trust as prior
from tools.probes.audit_successor import require, source_digest

prev = prior.prev
BASE = "c2d5de47612504fdc86f949c89723540bccea4bb"
REPORT = ROOT / "reports/research/source_dependence"
PINS = prior.PUBLISHED
PUBLISHED = {
    71: "c959794600ed8ee26d816402083120878839d9e22ee6b1b377bfecf238c03c9d",
    83: "809c6a2dc1d4c8ba6ce1041e0f2e4a706fea9353a0171681c7dfdde2e67d0de4",
}
LEARNING = {
    71: "054acdbce610b2b37fa135096d3aae372f0707c8abe85df9ac0e55abb0c6ce23",
    83: "5b93918559a2457545baf931edc1c463825524e0fd97b6adcc5122195796d2f4",
}
SOURCES = ("a", "b", "c")
MODES = ("clean", "collude", "coalition", "partial", "twin", "compromised", "refused")
ARMS = ("A", "U", "I", "B")
ROLL = ("collude/A", "collude/I", "collude/B", "partial/I", "partial/B")


def reference(cfg):
    seed = cfg["seed"]
    path = prior.REPORT/f"seed{seed}"
    raw, learned = [(path/name).read_bytes() for name in ("trace.jsonl", "learning.jsonl")]
    require(sha256(raw).hexdigest() == PINS[seed] and sha256(learned).hexdigest() == LEARNING[seed],
            "Published trust evidence changed")
    old = json.loads(raw.splitlines()[0])
    ref = prior.reference(old)
    for k in old.keys() - {"base", "fixed", "initial", "learning_sha", "source", "versions"}:
        require(cfg[k] == old[k], f"Configuration drift {k}")
    files = old["source"]["files"] | {
        "tools/probes/dependence_ab.py": sha256((ROOT/"tools/probes/dependence_ab.py").read_bytes()).hexdigest()}
    require(cfg["source"]["files"] == files, "Live source drift")
    archive = {t["stage"]: t for t in map(json.loads, learned.splitlines())}
    return *ref, archive


def feedback_fn(mode, seed, rows, links, terms, keys, vocab):
    expressions = {keys.index(vocab[1][tuple(e.split())]): e for e in prev.data.EXPRESSIONS}
    labels = {expressions[terms[i]]: rows[i]["ids"][-1] == rows[f]["ids"][-1]
              for i, f in links.items()}
    rng = random.Random(seed)
    selected = set()
    for sign in (False, True):
        selected.update(rng.sample(sorted(k for k, s in labels.items() if s == sign), 3))
    corrupt = {"clean": "", "compromised": "", "twin": "a", "coalition": "ab",
               "collude": "abc", "refused": "abc", "partial": "ab"}[mode]

    def respond(q, truth):
        if q["source"] == "sensor":
            if mode == "refused":
                return None
            return not truth if mode == "compromised" else truth
        flips = sum(i in terms and (mode != "partial" or expressions[terms[i]] in selected)
                    for i in [q["left"], q["right"]])
        return not truth if q["source"] in corrupt and flips == 1 else truth
    return respond


def graph(votes, checked):
    """Derive components by reachability from the independently replayed error sets."""
    errors = {s: {k for k, y in checked.items() if v[k] != y} for s, v in votes.items()}
    neighbors = {s: {s} for s in votes}
    edges = []
    for a, b in combinations(SOURCES, 2):
        overlap = sorted(errors[a] & errors[b])
        matches = sum(x == y for x, y in zip(votes[a], votes[b], strict=True))
        linked = len(overlap) >= 2 and matches >= 9
        if linked:
            neighbors[a].add(b)
            neighbors[b].add(a)
        edges.append(dict(left=a, right=b, common=12, agree=matches, shared_errors=overlap,
                          linked=linked))
    components = []
    for s in SOURCES:
        reach = neighbors[s].copy()
        for _ in SOURCES:
            reach.update(*[neighbors[k] for k in reach])
        if sorted(reach) not in components:
            components.append(sorted(reach))
    return edges, components


def rank(masks, options, live, groups, votes):
    powers = lcm(*map(len, groups))
    scores = []
    for m in live:
        predicted = [m in r[3] for r in options]
        cost, support = 1, {}
        for group in groups:
            for s in group:
                agreements = sum(x == y for x, y in zip(votes[s], predicted, strict=True))
                denominator = factorial(agreements)*factorial(12-agreements)
                cost *= (factorial(12)//denominator)**(powers//len(group))
                if agreements in (0, 12):
                    support[s] = 1 if agreements == 12 else -1
        scores.append((cost, masks.index(m), sorted([s, v] for s, v in support.items())))
    scores.sort()
    minimum, top, support = scores[0]
    alternative = scores[1][0]
    accept = bool(support) and alternative >= minimum*4**powers
    return dict(winner=top, cost=minimum, runner=alternative, scale=powers,
                supporting_views=support, sufficient=accept)


def replay(trial, rows, links, vocab, log, masks, keys, terms, by_head):
    stage, seed = trial["stage"], trial["seed"]
    mode, arm = stage.split("/")
    answer = feedback_fn(mode, seed, rows, links, terms, keys, vocab)
    if arm == "A":
        return prior.check_session(trial, rows, links, log, masks, keys, terms, by_head,
                                   feedback=answer)
    batch, = trial["batches"]
    witness = None if arm == "U" else "sensor"
    require(trial["trust"] is None and batch["seed"] == seed and batch["sources"] == list(SOURCES)
            and batch["witness"] == witness and batch["initial"] == len(masks) == 924
            and batch["budget"] == 42 and
            batch["policy"] == ("independent" if arm == "I" else "grouped"), "Panel configuration")
    masks = sorted(masks, key=lambda m: tuple((m >> k) & 1 for k in range(len(keys))))
    options = prior.prior.partitions(rows, masks, terms, by_head, True)
    require(len(options) == 12, "Unexpected number of tests")
    history = iter(batch["history"])
    votes = {s: [] for s in SOURCES}
    units = trial["units"]

    def take(k, s):
        _, i, j, _ = options[k]
        action = "observe" if s == witness else "report"
        text = f'Do “{units[i-1][:-1]}” and “{units[j-1][:-1]}” describe the same outcome?'
        q = dict(turn=len(log)+1, action=action, source=s, index=k, left=i, right=j, text=text)
        item = next(history, None)
        require(item and item["question"] == q, "Speaker or challenge drift")
        truth = rows[links[i]]["ids"][-1] == rows[j]["ids"][-1]
        same = answer(q, truth)
        require(item["same"] is same, "Observation drift")
        log.append([stage, q["turn"], s, action, i, j, truth, same, None, None, None, None, text])
        return same

    for k in range(len(options)):
        for s in SOURCES:
            votes[s].append(take(k, s))
    verified, attempted, live = {}, set(), set(masks)
    while witness and len(verified) < 3 and len(log) < 42:
        priorities = {}
        for k, (_, _, _, yes) in enumerate(options):
            minority = min(len(live & yes), len(live - yes))
            if k not in attempted and minority:
                split = len({v[k] for v in votes.values()}) > 1
                priorities[k] = (split if len(verified) < 2 else not split, minority)
        best = max(priorities.values())
        ties = [k for k in priorities if priorities[k] == best]
        k = random.Random(seed+len(attempted)).choice(ties)
        attempted.add(k)
        y = take(k, witness)
        if y is not None:
            verified[k] = y
            live = {m for m in live if (m in options[k][3]) == y}
    require(next(history, None) is None and batch["checks"] == len(verified)
            and batch["remaining_after_checks"] == len(live), "Witness constraint drift")
    edges, components = graph(votes, verified)
    require(edges == batch["pairs"] and components == batch["groups"], "False dependency")
    ranking = None
    stop = "unverified" if not witness else "budget"
    if verified:
        groups = [[s] for s in SOURCES] if arm == "I" else components
        ranking = rank(masks, options, live, groups, votes)
        stop = "confirmed" if ranking["sufficient"] else "weak_evidence"
    require(ranking == batch["ranking"], "Family likelihood drift")
    require(batch["stop"] == stop and batch["deferred"] == (stop != "confirmed"), "Decision drift")
    return [masks[ranking["winner"]]] if stop == "confirmed" else masks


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
    cases, before, empty, passive, archive = reference(cfg)
    require(sha256(raw).hexdigest() == PUBLISHED[seed] or
            cfg["source"]["runtime_source_sha256"] == source_digest(), "Live source drift")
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
    require([t["stage"] for t in records] == [m+"/"+a for m in MODES for a in ARMS]
            and all(t["seed"] == seed for t in records), "Training order drift")
    trials, active, learning, details, questions, edges = {}, {}, {}, [], [], []
    for trial in records:
        stage = trial["stage"]
        trials[stage] = trial
        mode, arm = stage.split("/")
        if arm == "A" and mode in ("clean", "collude", "twin"):
            require(trial == dict(archive[mode+"/B"], stage=stage), "Historical training drift")
        if arm == "B":
            hist = trial["batches"][0]["history"]
            require(hist == trials[mode+"/I"]["batches"][0]["history"] and
                    hist[:36] == trials[mode+"/U"]["batches"][0]["history"], "Unequal evidence")
        rows = prev.observations(trial, units, vocab, sensory)
        require(trial["events"] == passive["events"], "Sensory drift")
        for key in ("memory", "trust"):
            require(prev.memory_digest(trial[key]) == trial[key+"_sha"], "State fingerprint")
        log = []

        def verify(masks, keys, terms, by_head):
            return replay(trial, rows, pairs, vocab, log, masks, keys, terms, by_head)

        active[stage], batch = prev.check_prediction(trial, rows, vocab, verify)
        scores, detail = prev.score(units, pairs, batch)
        report, = trial["batches"]
        for edge in report.get("pairs", []):
            edges.append([stage, edge["left"], edge["right"], edge["common"], edge["agree"],
                          json.dumps(edge["shared_errors"]), edge["linked"]])
        learning[stage] = dict(**scores, checks=report.get("checks", 0),
                               links=sum(e["linked"] for e in report.get("pairs", [])),
                               groups=report.get("groups"), ranking=report.get("ranking"),
                               remaining_after_checks=report.get("remaining_after_checks"), units=len(units), active=len(active[stage]),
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
    summary = dict(seed=seed, trace_sha256=sha256(raw).hexdigest(), learning_sha256=cfg["learning_sha"],
                   previous=PINS[seed], learning=learning, metrics=metrics, answers=len(answers),
                   ticks=ticks, signed_checks=checks, restored=end["restored"], projector=cfg["projector"])
    return {"summary.json": json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)+"\n",
            "edges.csv": prev.ep.table("stage source1 source2 common agree shared_errors linked", edges),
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
