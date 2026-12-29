"""Recompute both Frontier 03.3.5 decisions from native receipt logs without Torch."""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

from tools.probes import frontier_episode as episode
from tools.probes import frontier_episode_panel as ep
from tools.probes import frontier_lexical as lex
from tools.probes import frontier_lexical_panel as lp
from tools.probes import frontier_terminal as terminal
from tools.probes.frontier_initiation_audit import (
    EOS, PIN, RUNTIME, finite, keyed, one, require, same, sha, validate_observation)
from tools.probes.frontier_role_space_audit import metrics
from tools.probes.frontier_role_space_panel import WORDS, curriculum

MARK = "FRONTIER0335 "
SHORT = ("red", "bag")


def parse(text):
    return [json.loads(line.split(MARK, 1)[1]) for line in text.splitlines() if MARK+"{" in line]


def identifier(start):
    return str(start["seed"])+("-"+start["cohort"] if start["study"] == "lexical" else "")


def layout(study):
    if study == "lexical":
        return lex.ARMS, lp.SIZE, list(lp.blocks()), 6
    if study == "terminal":
        return terminal.ARMS, terminal.SIZE, list(terminal.blocks()), 10
    require(study == "episode", "unknown study")
    return episode.ARMS, ep.SIZE, list(ep.blocks()), 10


def audit_bounds(raw):
    start, end = one(raw, "start"), one(raw, "end")
    study = start["study"]
    primary = study == "lexical"
    arms, size, blocks, waves = layout(study)
    counts = dict(start=1, labels=1, train=waves, trained=1, response=size, repeat=len(arms), end=1)
    if primary:
        counts.update(block=len(blocks), fit=1)
    else:
        counts.update(snapshot=1)
        if study == "terminal":
            counts.update(phase=waves)
    require(Counter(r["stage"] for r in raw) == counts, "stage coverage")
    source = start["source"]
    require(raw[0] == start and raw[-1] == end and start["seed"] == end["seed"]
            and start["seed"] in (lex.SEEDS if primary else ep.SEEDS)
            and start["arms"] == list(arms) and start["pin"] == PIN and start["vocab"] == 50257
            and start["shape"] == [4, 256] and source["runtime_source_sha256"] == RUNTIME
            and source["source_checkout_tracked_dirty"] is False
            and re.fullmatch("[0-9a-f]{40}", source["source_checkout_sha"])
            and sha(source["diagnostic_source_sha256"]), "unexpected source")
    require(end["total"] == size and end["installed"] is False and end["restored"] is True
            and sha(end["owner"]) and end["owner"] == one(raw, "trained")["owner"], "state drift")
    labels = one(raw, "labels")["mapping"]
    require(set(labels) == set(WORDS) and len(set(labels.values())) == 9
            and all(type(i) is int and 0 <= i < EOS for i in labels.values()), "invalid labels")
    train = keyed([r for r in raw if r["stage"] == "train"], range(1, waves+1), "wave")
    for w, row in train.items():
        require(row["presentations"] == len(curriculum(w) if primary else ep.schedule(w))
                and all(type(row[k]) is int and row[k] > 0 for k in ("ticks", "mesh", "dendritic")),
                "teaching receipt")
        if not primary:
            require(row["events"] == [18, 18, 9] and type(row["eventless"]) is int
                    and 0 <= row["eventless"] <= 45, "unexpected echo phases")
    reps = keyed([r for r in raw if r["stage"] == "repeat"], arms, "arm")
    group = {}
    responses = [r for r in raw if r["stage"] == "response"]
    require([(r["block"], r["key"]) for r in responses] ==
            [(block, t.key) for block, _, ts in blocks for t in ts], "order or coverage")
    for block, arm, ts in blocks:
        if block in arms:
            require(reps[arm]["identical"] is True and reps[arm]["key"] == ts[0].key, "repeat failed")
        g = {r["key"]: r for r in responses if r["block"] == block}
        for t in ts:
            row = g[t.key]
            validate_observation(row, t, arm, labels)
            if arm == "stock":
                require(row["route"] == {"status": "stock"}, "modified stock")
            if block == "after":
                require(same(row, group["before"][t.key]), "lexical drift")
            if block in arms and block != "stock":
                stock = group["stock"][t.key]
                require((row["upstream"], row["ca3"]) == (stock["upstream"], stock["ca3"]),
                        "upstream mismatch")
                if row["route"]["status"] != "addressed":
                    require(same(row, stock), "inactive response changed")
                else:
                    z = row["route"]
                    require(.05 < z["gap"] <= 2.00001 and 0 < z["support"] <= 1, "bad address evidence")
        group[block] = g
    job = dict(tag=identifier(start), seed=start["seed"], study=study, source=source,
               owner=end["owner"], labels=labels, training=list(train.values()),
               finishes=dict(Counter(r["finish"] for r in responses)),
               recovery=sum(s["recovery"] for r in responses for s in r["steps"]))
    return job, group


def lexical_summary(group):
    def pole(w):
        a, b = [group[f"{w}.{v}"]["ca3"] for v in (0, 2)]
        if a == b and len(a) == 1 and a[0] >= 0:
            return a[0]
    indices = [pole(w) for w in WORDS]
    short = [pole(w) for w in SHORT]
    hits = [k for k, r in group.items() if r["exact"]]
    return dict(exact=len(hits), seen=sum(k.endswith(".0") for k in hits),
                held=sum(k.endswith(".2") for k in hits), short=sum(k.split(".")[0] in SHORT for k in hits),
                hits=hits, consistent=indices, distinct=len(set(indices)-{None}),
                red_bag=short, split=None not in short and len(set(short)) == 2)


def contrast(a, b):
    kept = set(a["hits"]) & set(b["hits"])
    return dict(gain=sorted(set(a["hits"])-kept), loss=sorted(set(b["hits"])-kept))


def controls(g, stock):
    c = Counter()
    complete = [0]*3
    for k, r in g.items():
        if r["task"] == "fallback":
            c["safe"] += r["route"]["status"] != "addressed" and same(r, stock[k])
        if r["task"] == "joint":
            c["joint"] += r["exact"]
            z = r["route"]
            c["joint_address"] += z["status"] == "addressed" and z["row"] == 0 and z["target"] == int(k[-1])
        if r["task"] == "silence":
            stem = k.split(".", 1)[1]
            a, b = g[stem], g["two."+stem]
            ok = a["exact"] and r["exact"] and b["exact"]
            complete[int(stem[-3])] += ok
            c["ordinary"] += a["exact"]
            c["silent"] += r["exact"]
            c["two"] += b["exact"]
            c["shared_start"] += bool(a["exact"] and b["ids"][:1] == a["ids"][:1])
            c["joint_silence"] += a["exact"] and r["exact"]
            c["identical"] += a["ids"] == r["ids"] == b["ids"]
            c["triples"] += ok
    return dict(c, by_source=complete)


def lexical(raw, job, groups):
    mode = one(raw, "start")["cohort"]
    require(mode in lex.COHORTS and one(raw, "end")["cohort"] == mode, "cohort mismatch")
    candidates = one(raw, "labels")["candidates"]
    require(sorted(job["labels"].values()) == candidates, "unexpected input vocabulary")
    blocks = keyed([r for r in raw if r["stage"] == "block"], groups, "block")
    for b, r in blocks.items():
        require(r["count"] == len(groups[b]), "block mismatch")
    for r in list(blocks.values())+job["training"]:
        c = r["sensory"]
        require(set(c) == {"cues", "reads", "changed"} and
                all(type(n) is int and n >= 0 for n in c.values())
                and c["reads"] >= c["changed"], "sensory receipt")
        if mode == "native" or r.get("block") in ("raw", *lex.ARMS):
            require(sum(c.values()) == 0, "sensory contamination")
    if mode == "native":
        require(all(same(r, groups["raw"][k]) for k, r in groups["before"].items()), "native drift")
    fit = one(raw, "fit")
    require(fit["ridge"] == .05 and fit["count"] == 9 and 1 <= fit["prepared_rank"] <= 9
            and len(fit["gains"]) == 9 and all(0 <= g <= 1 for g in fit["gains"])
            and set(fit["cosines"]) == {"full", "omit", "transport", "shuffle"}
            and all(len(v) == 9 and all(finite(c) and abs(c) <= 1.00001 for c in v)
                    for v in fit["cosines"].values()), "bad calibration")
    poles = one(raw, "trained")["poles"]
    results, extra, word = {}, {}, {}
    for arm, _, cases in lp.blocks():
        if arm not in lex.ARMS:
            continue
        g = groups[arm]
        stats = metrics(g, job["labels"])
        stats.update(folds=0, bank_reads=0)
        by_word = Counter()
        for t in cases:
            r = g[t.key]
            if t.task == "relation":
                by_word[t.answer[0]] += r["exact"]
            if arm == "stock":
                continue
            z = r["route"]
            if z["status"] != "addressed":
                require(z["status"] in ("missing", "ambiguous", "conflict", "role", "unsupported",
                                        "collision", "degenerate"), "unknown status")
                continue
            require(z["target"] == z["used"] and z["target"] in range(3)
                    and z["row"] in range(3), "wrong destination")
            if arm == "direct":
                require(all(s["query"] == r["steps"][0]["query"] for s in r["steps"]), "direct drift")
            elif t.task == "relation":
                d = groups["direct"][t.key]
                require(all(z.get(k) == v for k, v in d["route"].items()) and
                        all(s["query"] == d["steps"][0]["query"] for s in r["steps"][1:]), "changed read")
            if arm in ("full", "shuffle"):
                require(z["anchors"] == 9, "incomplete full calibration")
            elif arm in ("transport", "omit") and t.task == "relation":
                idx = z["fold"]
                if idx is not None:
                    require(idx == WORDS.index(t.answer[0]) and z["anchors"] == 8 and
                            z["gain"] == (fit["gains"][idx] if arm == "transport" else 0.), "wrong fold")
                    stats["folds"] += 1
                else:
                    require(z["anchors"] == 0, "exclusion failure")
            elif arm == "bank" and z["pole"] is not None:
                require(z["pole"] in range(poles) and z["pole_score"] >= .45
                        and z["pole_gap"] > .08, "bank threshold")
                stats["bank_reads"] += t.task == "relation"
        if arm in lex.CONTROL:
            extra[arm] = controls(g, groups["stock"])
        results[arm], word[arm] = stats, dict(by_word)
    matched = [(groups["direct"][k], r) for k, r in groups["transport"].items() if r["task"] == "relation"]
    job.update(rescues=sum(d["ids"] == [EOS] and t["exact"] for d, t in matched),
               new_stops=sum(d["ids"] != [EOS] and t["ids"] == [EOS] for d, t in matched),
               cohort=mode, raw=lexical_summary(groups["raw"]), before=lexical_summary(groups["before"]),
               poles=poles, fit=fit, blocks=blocks, arms=results, controls=extra, words=word,
               vs_direct=contrast(results["transport"], results["direct"]))


def episodic(raw, job, groups):
    snap = one(raw, "snapshot")
    require(snap["restored"] is True and snap["confirmed"] == 6 and snap["counts"] == [2]*6 and snap["pending"] == 1
            and snap["conflicts"] == 1 and snap["factors"] == [6, 4, 64], "memory mismatch")
    results, extra = {}, {}
    tests = {t.key: t for t in ep.panel() if t.task == "relation"}
    paired = {(t.key[0], t.cue, t.key[-1]): t for t in tests.values()}
    require(len(paired) == 36, "bad context counterfactual")
    for arm in episode.ARMS:
        g = groups[arm]
        hits, redirected, addressed, matched = [], 0, 0, 0
        items = []
        for k, r in g.items():
            z = r["route"]
            if z["status"] == "addressed":
                w = z["weights"]
                require(len(w) == 3 and all(finite(n) and 0 <= n <= 1 for n in w)
                        and math.isclose(sum(w), 1.) and z["target"] in range(3)
                        and z["source"] in range(3) and z["row"] in range(6), "bad schedule")
                if arm == "content":
                    require(w == [1, 0, 0], "changed fixed plan")
            else:
                require(z["status"] in ("stock", "unsupported", "missing", "ambiguous", "refused",
                                        "degenerate", "unknown_context", "uncertain_instruction"), "unknown status")
            if r["task"] != "relation":
                continue
            items.append(r)
            t = tests[k]
            if r["exact"]:
                hits.append(k)
            peer = paired[str(1-int(k[0])), t.cue, k[-1]]
            require(t.answer != peer.answer, "context does not change target")
            redirected += r["ids"] == [job["labels"][peer.answer[0]], EOS]
            matched += groups["bound"][k]["exact"]
            addressed += (z["status"] == "addressed" and z["target"] == int(k[-1])
                          and z["source"] == int(t.source)
                          and z["row"] == (peer.row if arm == "exchange" else t.row))
        results[arm] = dict(n=len(items), exact=len(hits), hits=hits, redirected=redirected, addressed=addressed,
                            matched_bound=matched, stopped=sum(r["ids"] == [EOS] for r in items),
                            absent=sum(r["finish"] == "no_mesh_event" for r in items),
                            pairs=sum(t.mate in hits and t.key in hits and t.key[-3] < t.key[-1]
                                      for t in tests.values()))
        if arm in ("stock", "content", "bound"):
            extra[arm] = controls(g, groups["stock"])
    for k, r in groups["before"].items():
        require(r["route"]["status"] == "echo" and r["upstream"] == groups["raw"][k]["upstream"]
                and groups["after"][k]["route"] == r["route"], "echo drift")
    echo = {b: {v: sum(r["exact"] for k, r in groups[b].items() if k.endswith(v))
                for v in ("one", "two")} for b in ("before", "raw")}
    job.update(arms=results, controls=extra, echo=echo, snapshot=snap,
               vs_content=contrast(results["bound"], results["content"]))


def audit(raw):
    job, groups = audit_bounds(raw)
    require(job["study"] in ("lexical", "episode"), "use the paired terminal audit")
    (lexical if job["study"] == "lexical" else episodic)(raw, job, groups)
    return job


def transfer(group):
    def total(arm, metric):
        return sum(j["arms"][arm][metric] for j in group)
    diffs = [j["arms"]["transport"]["exact"]-j["arms"]["direct"]["exact"] for j in group]
    return (min(diffs) >= 0 and sum(d > 0 for d in diffs) >= 3
            and all(total("transport", k) > total(a, k) for a in ("direct", "omit") for k in ("exact", "pairs"))
            and all(j["arms"]["transport"]["exact"] > j["arms"]["shuffle"]["exact"]
                    and all(j["arms"][a]["folds"] == 36 for a in ("omit", "transport"))
                    and all(c["safe"] == 3 for c in j["controls"].values()) for j in group))


def decisions(jobs):
    index = {j["tag"]: j for j in jobs}
    tags = [f"{s}-{a}" for s in lex.SEEDS for a in lex.COHORTS]+[str(s) for s in ep.SEEDS]
    require(len(jobs) == len(index) and sorted(index) == sorted(tags), "incomplete or duplicated jobs")
    require(all(j["labels"] == jobs[0]["labels"] for j in jobs), "mixed labels")
    for study in ("lexical", "episode"):
        sources = [j["source"] for j in jobs if j["study"] == study]
        require(all(x == sources[0] for x in sources), "mixed study snapshots")
    pairs = [(index[f"{s}-native"]["before"], index[f"{s}-contrast"]["before"]) for s in lex.SEEDS]
    separated = (all(b["split"] for a, b in pairs) and sum(b["short"] > a["short"] for a, b in pairs) >= 3
                 and all(b["exact"]-b["short"] >= a["exact"]-a["short"] for a, b in pairs)
                 and sum(b["held"]-a["held"] for a, b in pairs) > 0)
    tx = {a: transfer([index[f"{s}-{a}"] for s in lex.SEEDS]) for a in lex.COHORTS}
    instructions = all(c["triples"] == 3 for tag in tags[:8] for c in index[tag]["controls"].values())
    context, phase = [], []
    for s in ep.SEEDS:
        j = index[str(s)]
        a, c = j["arms"], j["controls"]
        context.append(a["bound"]["exact"] > max(a[x]["exact"] for x in ("stock", "exchange"))
                       and a["exchange"]["redirected"] > a["exchange"]["exact"])
        phase.append(c["bound"]["triples"] > max(c[x]["triples"] for x in ("stock", "content"))
                     and min(c["bound"]["by_source"]) > 0 and not j["vs_content"]["loss"]
                     and a["rotate"]["matched_bound"] > a["rotate"]["exact"]
                     and all(v["safe"] == 4 for v in c.values()))
    return dict(separation=separated, transfer=tx, lexical_instructions=instructions,
                context=all(context), phase=all(phase), installation=False)


def read(paths):
    logs = [parse(p.read_text(encoding="utf-8")) for p in paths]
    jobs = [audit(raw) for raw in logs]
    return dict(decisions=decisions(jobs), jobs=sorted(jobs, key=lambda j: j["tag"])), logs


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("logs", nargs=11, type=Path)
    result, _ = read(cli.parse_args().logs)
    print(json.dumps(result, indent=2, allow_nan=False))
