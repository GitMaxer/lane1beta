"""Audit 03.3.4's exploratory role-space extension, including failures."""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

from tools.probes.frontier_factor_tables import table
from tools.probes.frontier_initiation_audit import (
    EOS, PIN, RUNTIME, keyed, one, parse, require, same, sha, validate_observation)
from tools.probes.frontier_initiation_tables import ledger
from tools.probes.frontier_role_space_panel import (
    ROLES, SEEDS, WORDS, curriculum, lexical_probes, panel)
from tools.probes.frontier_role_space import ARMS

TOTALS = dict(start=1, labels=1, train=6, trained=1, calibration=1, response=279, repeat=5, end=1)


def metrics(group, labels):
    cases = {t.key: t for t in panel() if t.task == "relation"}
    hits = {k for k in cases if group[k]["exact"]}
    directions, pairs, order_pairs = Counter(), 0, 0
    by_role = Counter()
    alternate = 0
    for k, t in cases.items():
        w, row, src, dest = map(int, k.split("."))
        if k in hits:
            directions[f"{src}→{dest}"] += 1
        if src < dest and k in hits and t.mate in hits:
            pairs += 1
        peer = f"{w}.{row}.{src}.{3-src-dest}"
        if dest < 3-src-dest and k in hits and peer in hits:
            by_role[src] += 1
        alternate += group[k]["ids"] == [labels[cases[peer].answer[0]], EOS]
        if w == 0 and k in hits and f"1.{(row-src)%3}.{src}.{dest}" in hits:
            # Offsets of person/color/object in world one are 0,+1,-1 (mod 3).
            order_pairs += 1
    xs = [group[k] for k in cases]
    return dict(exact=len(hits), pairs=pairs, assignments=order_pairs, requests=sum(by_role.values()),
                by_source=[by_role[i] for i in range(3)], directions=dict(directions),
                hits=sorted(hits), alternate=alternate,
                addressed=sum(correct_route(group[k]["route"], t) for k, t in cases.items()),
                stopped=sum(r["ids"] == [EOS] for r in xs),
                second=sum(r["ids"] == [EOS] and r["rank"] == r["worst"] == 2 for r in xs),
                absent=sum(r["finish"] == "no_mesh_event" for r in xs),
                first=sum(r["steps"][0]["event"] for r in xs),
                copied=sum(group[k]["ids"][:1] == [labels[t.cue]] for k, t in cases.items()))


def correct_route(z, t):
    if z["status"] != "addressed":
        return False
    target = int(t.key.split(".")[-1])
    sources = ([int(t.source)] if t.source is not None else sorted(set(range(3))-{target}))
    return z["row"] == t.row and z["target"] == target and z["source"] == sources


def lexical_agreement(group, before):
    """Post-hoc only. Compare full rollouts, including incorrect lexical responses."""
    counts = Counter()
    for t in panel():
        if t.task != "relation":
            continue
        word = t.answer[0]
        seen, held = (before[f"{word}.{i}"] for i in (0, 2))
        r = group[t.key]
        ready = seen["exact"] and held["exact"]
        counts["ready"] += ready
        counts["hits_ready"] += ready and r["exact"]
        counts["hits_other"] += not ready and r["exact"]
        for key, ref in (("seen", seen), ("held", held)):
            matched = r["ids"] == ref["ids"] and r["finish"] == ref["finish"]
            counts[key] += matched
            counts[key+"_wrong"] += matched and not r["exact"]
        for key in ("query", "feature"):
            counts[key] += r["steps"][0][key] == seen["steps"][0][key]
    return dict(counts)


def controls(group, stock):
    counts = Counter()
    for t in panel():
        r = group[t.key]
        if t.task == "order":
            counts["reordered_exact"] += r["exact"]
            counts["reordered_same"] += r["ids"] == group[t.key[6:]]["ids"]
        if t.task == "fallback":
            counts["fallback"] += r["route"]["status"] != "addressed" and same(r, stock[t.key])
        if t.task == "joint":
            counts["joint"] += r["exact"]
            counts["joint_address"] += correct_route(r["route"], t)
        if t.task == "silence":
            k = t.key[len("silence."):]
            double, normal = group["two."+k], group[k]
            counts["silent"] += r["exact"]
            counts["two"] += double["exact"]
            counts["identical"] += normal["ids"] == r["ids"] == double["ids"]
            counts["all"] += normal["exact"] and r["exact"] and double["exact"]
            counts["different_queries"] += len({x["steps"][0]["query"] for x in (normal, r, double)}) == 3
            counts["different_reads"] += len({x["steps"][0]["feature"] for x in (normal, r, double)}) == 3
    return dict(counts)


def validate_route(row, arm):
    z = row["route"]
    if arm == "stock":
        require(z == {"status": "stock"}, "stock intervention")
    elif z["status"] == "addressed":
        src = z["source"]
        require(src and src == sorted(set(src)) and all(i in range(3) for i in src)
                and z["row"] in range(3) and z["target"] in range(3) and z["used"] in range(3)
                and not (set(src) & {z["target"], z["used"]})
                and (z["target"] != z["used"]) == (arm == "swap")
                and .05 < z["gap"] <= 2.00001 and 0 < z["support"] <= 1, "invalid contraction")
        if arm == "context":
            require(1e-8 < z["context_norm"] <= 1.00001
                    and math.isclose(z["cosine"], math.cos(math.radians(20)), abs_tol=1e-9),
                    "wrong context angle")
        else:
            require(z["context_norm"] is None and z["cosine"] is None, "context contamination")
    else:
        require(z["status"] in ("missing", "ambiguous", "conflict", "role", "unsupported",
                                "collision", "weak_context", "degenerate", "no_alternative"), "bad fallback")


def audit(raw, seed):
    require(Counter(r["stage"] for r in raw) == TOTALS, "stage count")
    start, end = one(raw, "start"), one(raw, "end")
    src = start["source"]
    require(start["study"] == "role_space" and start["seed"] == seed == end["seed"]
            and start["arms"] == list(ARMS) and start["shape"] == [4, 256]
            and start["vocab"] == 50257 and start["pin"] == PIN
            and src["runtime_source_sha256"] == RUNTIME and src["source_checkout_tracked_dirty"] is False
            and re.fullmatch("[0-9a-f]{40}", src["source_checkout_sha"])
            and sha(src["diagnostic_source_sha256"]), "runtime mismatch")
    labels = one(raw, "labels")["mapping"]
    require(set(labels) == set(WORDS) and len(set(labels.values())) == 9
            and all(type(i) is int and 0 <= i < EOS for i in labels.values()), "label map")
    train = keyed([r for r in raw if r["stage"] == "train"], range(1, 7), "wave")
    require(all(r["presentations"] == len(curriculum(i)) and min(r["mesh"], r["dendritic"], r["ticks"]) > 0
                for i, r in train.items()), "bad teaching receipts")
    fit = one(raw, "calibration")
    require(fit["count"] == len(fit["cosines"]) == 9 and fit["ridge"] == .05
            and 0 < fit["rank"] <= 9 and 0 < fit["prepared_rank"] <= 9
            and all(abs(x) <= 1.00001 for x in fit["cosines"]), "invalid alignment")
    require(sha(end["owner"]) and end["owner"] == one(raw, "trained")["owner"]
            and end["total"] == 279 and end["restored"] is True and end["installed"] is False, "drift")
    tests, lex = list(panel()), list(lexical_probes())
    rep = keyed([r for r in raw if r["stage"] == "repeat"], ARMS, "arm")
    require(all(r["identical"] is True and r["key"] == tests[0].key for r in rep.values()), "repeat")
    groups, results, safe = {}, {}, {}
    for block in ("before", *ARMS, "after"):
        arm = {"before": "stock", "after": "context"}.get(block, block)
        active = tests
        if block == "swap":
            active = [t for t in tests if t.task == "relation"]
        if block in ("before", "after"):
            active = [t for t in lex if block == "before" or t.key.endswith(".2")]
        group = keyed([r for r in raw if r["stage"] == "response" and r["block"] == block],
                      [t.key for t in active], "key")
        groups[block] = group
        for t in active:
            r = group[t.key]
            validate_observation(r, t, arm, labels)
            validate_route(r, arm)
            if block == "after":
                require(r["route"]["status"] == "unsupported" and same(r, groups["before"][t.key]),
                        "held-out lexical drift")
            if block in ARMS:
                stock = groups["stock"][t.key]
                require(r["upstream"] == stock["upstream"] and r["ca3"] == stock["ca3"], "upstream drift")
                if r["route"]["status"] != "addressed":
                    require(same(r, stock), "inactive response drift")
                elif arm != "swap":
                    direct = groups["direct"][t.key]
                    require(all(s["query"] == direct["steps"][0]["query"] for s in r["steps"][1:]),
                            "inconsistent continuation")
        if block in ARMS:
            results[arm] = metrics(group, labels)
            if block != "swap":
                safe[arm] = controls(group, groups["stock"])
    lexical = [k for k, r in groups["before"].items() if r["exact"]]
    agreement = {a: lexical_agreement(groups[a], groups["before"]) for a in ARMS}
    return dict(seed=seed, source=src, labels=labels, training=list(train.values()), owner=end["owner"],
                agreement=agreement,
                calibration=fit, lexical=lexical, qualified=len(lexical) == 18, arms=results, controls=safe)


def combine(jobs):
    require(tuple(j["seed"] for j in jobs) == SEEDS and
            all(j["source"] == jobs[0]["source"] and j["labels"] == jobs[0]["labels"] for j in jobs),
            "mixed sources or missing owners")
    q = [j for j in jobs if j["qualified"]]
    def passes(j):
        a = j["arms"]["aligned"]
        return (all(a[k] > j["arms"][other][k] for k in ("exact", "pairs")
                    for other in ("stock", "direct"))
                and a["exact"] > j["arms"]["swap"]["exact"] and min(a["by_source"]) > 0
                and all(v["fallback"] == 3 for v in j["controls"].values()))

    return dict(jobs=jobs, qualified=[j["seed"] for j in q],
                transfer=len(q) >= 2 and all(passes(j) for j in q),
                instruction=len(q) >= 2 and all(j["controls"]["context"]["all"] > 0
                    and set(j["arms"]["aligned"]["hits"]) <= set(j["arms"]["context"]["hits"]) for j in q),
                install_authorized=False)


def render(result):
    jobs = result["jobs"]
    out = ["# Three-role extension · Native measurements", "",
           "[Design](ROLE_SPACE.md) · [Interpretation](RESULTS.md)", "",
           f"Qualified instances {len(result['qualified'])}/{len(jobs)}. "
           f"Narrow transfer {'passed' if result['transfer'] else 'did not pass'}. "
           f"The instruction test {'passed' if result['instruction'] else 'did not pass'}.", "",
           "Each owner contributes 36 questions, for 144 in total. Pairs means both directions correct. "
           "Assignments means the same request was correct on both assignments. "
           "Requests means both different role requests succeeded on the same cue in the same scene. "
           "Each has 18 opportunities per owner. Alternative means the other valid role output "
           "with EOS. First counts available first events, missing counts any missing decision. "
           "Second counts immediate EOS with the target uniquely second. Address checks the cue, "
           "row and requested role before any swap. Stock has no addressing module.", ""]
    fields = ("exact", "pairs", "assignments", "requests", "alternate", "first",
              "absent", "stopped", "second", "copied", "addressed")
    headings = ["Arm", "Exact", "Pairs", "Assignments", "Requests", "Alternative", "First",
                "Missing", "EOS", "Second", "Copies", "Address"]
    table(out, headings, [[a, *[sum(j["arms"][a][k] for j in jobs) for k in fields]] for a in ARMS])
    out.extend(["## Lexical agreement · exploratory", "",
                "For each relational target word, ready means that both lexical controls were "
                "correct before the panel. Match means identical output IDs and termination to "
                "the indicated lexical control, even on errors. Wrong is the subset of matching "
                "rollouts with an incorrect answer. Query and read compare first-step hashes "
                "to the seen lexical prompt. Each word supplies four correlated questions per "
                "instance. This diagnostic has no effect on qualification or the decision.", ""])
    data = []
    for owner, group in [("All", jobs)]+[(j["seed"], [j]) for j in jobs]:
        for arm in (ARMS if owner == "All" else ("aligned",)):
            a = Counter()
            for j in group:
                a.update(j["agreement"][arm])
            data.append([owner, arm, f"{a['hits_ready']}/{a['ready']}",
                         f"{a['hits_other']}/{36*len(group)-a['ready']}",
                         *[a[k] for k in ("seen", "seen_wrong", "held", "held_wrong", "query", "feature")]])
    table(out, ["Owner", "Arm", "Ready exact", "Other exact", "Seen match", "Seen wrong",
                "Withheld match", "Withheld wrong", "Same query", "Same read"], data)
    out.extend(["The pooled totals include every owner. Below, each directional cell has six prompts. "
                "Order has six prompts and each other control has three. Same triple means all three "
                "instruction variants gave identical decisions. All exact means every instruction "
                "was obeyed. Query and read diversity count triples with three different hashes.", ""])
    for j in jobs:
        s = j["seed"]
        out.extend([f"## Seed {s}", "", f"[All outputs](roles-{s}.csv)", "",
                    f"Lexical {len(j['lexical'])}/18. Passed {', '.join(j['lexical']) or 'none'}. "
                    f"Input rank {j['calibration']['rank']}, prepared rank {j['calibration']['prepared_rank']}.", ""])
        table(out, headings, [[a, *[v[k] for k in fields]] for a, v in j["arms"].items()])
        ds = [(i, u) for i in range(3) for u in range(3) if i != u]
        table(out, ["Arm"]+[f"{ROLES[i]} → {ROLES[u]}" for i, u in ds],
              [[a]+[v["directions"].get(f"{i}→{u}", 0) for i, u in ds] for a, v in j["arms"].items()])
        table(out, ["Arm", "Order exact", "Order same", "Joint exact", "Joint address", "Fallback",
                    "Silent", "Two", "Same triple", "All exact", "Query diversity", "Read diversity"],
              [[a]+[v[k] for k in ("reordered_exact", "reordered_same", "joint", "joint_address",
                                   "fallback", "silent", "two", "identical", "all",
                                   "different_queries", "different_reads")] for a, v in j["controls"].items()])
    return "\n".join(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("logs", type=Path, nargs=4)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    logs = [parse(p.read_text(encoding="utf-8")) for p in args.logs]
    result = combine([audit(raw, s) for raw, s in zip(logs, SEEDS, strict=True)])
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
        for job, raw in zip(result["jobs"], logs, strict=True):
            ledger(args.out/f"roles-{job['seed']}.csv", raw, job, stimuli=list(lexical_probes())+list(panel()))
        (args.out/"ROLE_MEASUREMENTS.md").write_text(render(result), encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))
