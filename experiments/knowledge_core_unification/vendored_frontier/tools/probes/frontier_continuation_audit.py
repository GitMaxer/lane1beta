"""Reconcile native training and free speech for 03.3.6. Runs without Torch."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from statistics import median

from tools.probes import frontier_continuation as study
from tools.probes import frontier_continuation_transfer as transfer
from tools.probes.frontier_episode_panel import schedule
from tools.probes.frontier_initiation_audit import (
    EOS, PIN, RUNTIME, finite, keyed, one, require, same, sha, validate_observation)
from tools.probes.frontier_role_space_panel import WORDS

MARK = "FRONTIER0336 "
BLOCKS = list(study.blocks())
PROBES = {t.key: t for _, _, ts in BLOCKS for t in ts}
COMPARISONS = (("credit", "reference"), ("focus", "reference"),
               ("combined", "reference"), ("recovery", "combined"))
PHASES = ("first", "stop", "continue", "terminal")


def parse(text):
    return [json.loads(line.split(MARK, 1)[1]) for line in text.splitlines() if MARK+"{" in line]


def med(items):
    return median(items) if items else None


def target_ids(t, labels):
    return [labels[w] for w in t.answer]+[EOS] if t.task != "fallback" else []


def header(raw, replication=False):
    panel = transfer if replication else study
    s, end, snap = (one(raw, k) for k in ("start", "end", "snapshot"))
    source, seed, mode = s["source"], s["seed"], s["condition"]
    require(raw[0] == s and raw[-1] == end and
            Counter(r["stage"] for r in raw) == dict(start=1, labels=1, trained=1, end=1,
            train=10, credit=450, snapshot=1, repeat=len(study.ARMS), response=study.SIZE), "coverage")
    require(s["study"] == "continuation" and seed in panel.SEEDS and seed == end["seed"]
            and mode in panel.CONDITIONS and s["shape"] == [4, 256] and s["pin"] == PIN
            and s["vocab"] == 50257 and s["arms"] == list(study.ARMS)
            and source["runtime_source_sha256"] == RUNTIME and sha(source["diagnostic_source_sha256"])
            and source["source_checkout_tracked_dirty"] is False
            and re.fullmatch("[0-9a-f]{40}", source["source_checkout_sha"]), "identity")
    labels = one(raw, "labels")["mapping"]
    require(set(labels) == set(transfer.WORDS if replication else WORDS) and len(set(labels.values())) == 9
            and all(type(i) is int and 0 <= i < EOS for i in labels.values()), "lexicon")
    require(snap["restored"] is True and snap["confirmed"] == 6 and snap["counts"] == [2]*6
            and snap["pending"] == snap["conflicts"] == 1 and snap["factors"] == [6, 4, 64], "snapshot")
    require(end["restored"] is True and end["installed"] is False and end["total"] == study.SIZE
            and sha(end["owner"]) and end["owner"] == one(raw, "trained")["owner"], "state drift")
    return dict(tag=f"{seed}-{mode}", condition=mode, seed=seed, owner=end["owner"], replication=replication,
                labels=labels, source=source, snapshot=snap)


def check_score(score, target, event):
    if not event or target is None:
        require(score is None, "score without a target and activity")
        return
    require(type(score["winner"]) is int and 0 <= score["winner"] <= EOS
            and type(score["rank"]) is int and 1 <= score["rank"] <= EOS+1
            and finite(score["margin"]) and finite(score["target_eos"])
            and (score["rank"] == 1) == (score["margin"] >= 0)
            and (score["winner"] != target or score["rank"] == 1)
            and (score["margin"] <= 0 or score["winner"] == target), "invalid rank")
    if target == EOS:
        require(score["target_eos"] == 0, "incorrect EOS target")
    else:
        require(score["margin"] <= score["target_eos"]+1e-5 and
                (score["winner"] != EOS or abs(score["margin"]-score["target_eos"]) < 1e-5),
                "incorrect competitor margin")


def check_input(r, mode, pos, assisted):
    focus = assisted and pos == 1 and mode in ("focus", "combined", "recovery")
    require(r["pos"] == pos and sha(r["delivered"]) and r["focused"] is focus
            and type(r["winners"]) is int and r["winners"] >= 0 and type(r["event"]) is bool
            and all(finite(z) and abs(z) <= 1.00001 for z in (r["before"], r["after"]))
            and (r["encoded"] is None or finite(r["encoded"]) and abs(r["encoded"]) <= 1.00001),
            "invalid geometry")
    c = r["before"]
    expected = (4+c)/math.sqrt(17+8*c) if focus else c
    require(abs(r["after"]-expected) < 2e-6, "rotation mismatch")


def phase(r):
    return {0: "first", 1: "stop" if r["target"] == EOS else "continue", 2: "terminal"}[r["pos"]]


def credits(raw, job):
    waves = keyed([r for r in raw if r["stage"] == "train"], range(1, 11), "wave")
    items = [r for r in raw if r["stage"] == "credit"]
    mode = job["condition"]
    curriculum = transfer.schedule if job["replication"] else schedule
    for wave, total in waves.items():
        calls = [r for r in items if r["wave"] == wave]
        expected = [(p, v) for t in curriculum(wave) for p, v in enumerate(target_ids(t, job["labels"]))]
        require(len(calls) == 45 and total["presentations"] == 18 and total["events"] == [18, 18, 9]
                and total["ticks"] > 0 and total["dendritic"] == 45, "teaching schedule")
        for i, (r, (pos, v)) in enumerate(zip(calls, expected, strict=True)):
            check_input(r, mode, pos, True)
            check_score(r["pre"], v, r["event"])
            require((r["index"], r["pos"], r["target"]) == (i, pos, v)
                    and r["factor"] == study.multiplier(mode, pos, stop=v == EOS)
                    and type(r["extra"]) is int and 0 <= r["extra"] <= int(mode == "recovery" and pos == 1)
                    and type(r["credit_ticks"]) is int and r["credit_ticks"] >= 0
                    and finite(r["delta"]) and r["delta"] >= 0, "wrong teaching operation")
            if r["event"]:
                require(finite(r["gain"]) and r["gain"] > 0 and r["skip"] is None, "missing projector update")
            else:
                require(r["gain"] is None and r["delta"] == r["credit_ticks"] == 0
                        and r["skip"] == "no_mesh_winner_event", "fabricated credit")
        require(total["eventless"] == sum(r["winners"] == 0 for r in calls)
                and total["mesh"] == sum(r["event"] for r in calls), "inconsistent training totals")
    return items, list(waves.values())


def training_metrics(calls):
    observed = [r for r in calls if r["event"]]
    return dict(n=len(calls), missing=sum(r["winners"] == 0 for r in calls), updated=len(observed),
                correct=sum(r["pre"]["winner"] == r["target"] for r in observed),
                eos=sum(r["pre"]["winner"] == EOS for r in observed),
                rank=med([r["pre"]["rank"] for r in observed]),
                margin=med([r["pre"]["margin"] for r in observed]),
                delta=sum(r["delta"] for r in observed),
                gain=sum(r["gain"]*r["factor"] for r in observed),
                ticks=sum(r["credit_ticks"] for r in observed),
                extra=sum(r["extra"] for r in calls),
                recovered=sum(r["extra"] for r in observed),
                **{k: med([r[k] for r in calls if r[k] is not None]) for k in ("before", "after", "encoded")})


def route(r, t, arm):
    z = r["route"]
    if arm == "stock":
        require(z == {"status": "stock"}, "changed stock")
        return False
    if t.task == "lexical":
        require(z["status"] == "echo" and z["inputs"] == len(t.answer), "wrong imitation")
        return True
    if z["status"] != "addressed":
        require(z["status"] in ("unsupported", "missing", "ambiguous", "refused", "degenerate",
                                "unknown_context", "uncertain_instruction"), "unknown route")
        return False
    w = z["weights"]
    require(len(w) == 3 and all(finite(a) and 0 <= a <= 1 for a in w)
            and math.isclose(sum(w), 1.) and z["target"] in range(3) and z["source"] in range(3)
            and z["row"] in range(6) and .05 < z["gap"] <= 2.00001 and 0 < z["support"] <= 1,
            "invalid address")
    return True


def free(raw, job):
    blocks = list(transfer.blocks()) if job["replication"] else BLOCKS
    reps = keyed([r for r in raw if r["stage"] == "repeat"], study.ARMS, "arm")
    records = [r for r in raw if r["stage"] == "response"]
    require([(r["block"], r["key"]) for r in records] ==
            [(block, t.key) for block, _, ts in blocks for t in ts], "response order")
    groups, labels = {}, job["labels"]
    for block, arm, ts in blocks:
        if block == arm:
            require(reps[arm]["identical"] is True and reps[arm]["key"] == ts[0].key, "repeat")
        group = {r["key"]: r for r in records if r["block"] == block}
        for t in ts:
            row = group[t.key]
            validate_observation(row, t, arm, labels)
            active = route(row, t, arm)
            goal = target_ids(t, labels)
            require(len(row["steps"]) == len(row["path"]), "missing phase")
            for pos, (s, p) in enumerate(zip(row["steps"], row["path"], strict=True)):
                check_input(p, job["condition"], pos, active)
                require(p["event"] == s["event"], "event mismatch")
                if not active or not (pos == 2 and arm != "hold" or pos == 1 and arm in ("quiet", "roll")):
                    require(s["query"] == p["delivered"], "unplanned substitution")
                v = goal[pos] if pos < len(goal) else None
                check_score(p["score"], v, p["event"])
                if p["score"] is not None:
                    q = p["score"]
                    require(q["winner"] == s["winner"] and
                            (v != EOS or abs(q["margin"]-s["eos"]) < 1e-5), "score drift")
                    if pos == 0 and v != EOS:
                        require(q["rank"] == row["rank"] and abs(q["target_eos"]-row["target_eos"]) < 1e-5,
                                "inconsistent first rank")
            if block == "after":
                require(dict(row, block="before") == groups["before"][t.key], "imitation drift")
            if arm == "stock":
                continue
            other = groups["raw" if t.task == "lexical" else "stock"][t.key]
            require((row["upstream"], row["ca3"]) == (other["upstream"], other["ca3"]), "upstream drift")
            if not active:
                require(same(row, other) and row["path"] == other["path"], "inactive change")
            if arm in ("roll", "quiet", "hold"):
                ref = groups["bound"][t.key]
                k = 2 if arm == "hold" else 1
                require(row["route"] == ref["route"] and row["steps"][:k] == ref["steps"][:k]
                        and row["path"][:k] == ref["path"][:k], "counterfactual mismatch")
        groups[block] = group
    return groups


def outcome(r, labels):
    """Mutually exclusive outcomes on a double request, including missing events."""
    t = PROBES[r["key"]]
    a, b, _ = target_ids(t if t.answer[0] in labels else transfer.convert(t), labels)
    ids = r["ids"]
    if not ids:
        return "missing_first"
    if ids[0] == EOS:
        return "immediate"
    if ids[0] != a:
        return "wrong_first"
    if len(ids) == 1:
        return "missing_second"
    if ids[1] == EOS:
        return "early"
    if ids[1] != b:
        return "wrong_second"
    if r["exact"]:
        return "exact"
    return "missing_end" if len(ids) == 2 else "extra_word"


def doubles(group, labels):
    rows = [r for r in group.values() if r["task"] == "two"]
    states = {r["key"]: outcome(r, labels) for r in rows}
    visits = {r["key"]: r["path"][1]["score"] for r in rows if states[r["key"]] in
              ("early", "wrong_second", "exact", "extra_word", "missing_end")}
    require(len(rows) == 18 and all(visits.values()), "incomplete double panel")
    return dict(n=len(rows), statuses=dict(Counter(states.values())), outcomes=states,
                first=len(visits)+sum(v == "missing_second" for v in states.values()),
                prefix=sum(v in ("exact", "extra_word", "missing_end") for v in states.values()),
                exact=sum(v == "exact" for v in states.values()), visits=len(visits),
                second={k: v for k, v in visits.items()},
                rank=med([v["rank"] for v in visits.values()]),
                advantage=med([v["target_eos"] for v in visits.values()]),
                runner_up=sum(v["rank"] == 2 and v["winner"] == EOS for v in visits.values()),
                absent=sum(r["finish"] == "no_mesh_event" for r in rows))


def answers(groups, arm):
    group = groups[arm]
    ordinary = [k for k, r in group.items() if r["task"] == "relation" and r["exact"]]
    silent = [k for k, r in group.items() if r["task"] == "silence" and r["exact"]]
    joint = [k for k in ordinary if "silence."+k in silent]
    complete = [k for k in joint if group["two."+k]["exact"]]
    return dict(ordinary=ordinary, silent=silent, joint=joint, triples=complete,
                by_source=[sum(int(PROBES[k].source) == i for k in complete) for i in range(3)],
                safe=sum(r["route"]["status"] != "addressed" and same(r, groups["stock"][k])
                         for k, r in group.items() if r["task"] == "fallback"))


def audit(raw, replication=False):
    job = header(raw, replication)
    calls, waves = credits(raw, job)
    groups = free(raw, job)
    responses = [r for r in raw if r["stage"] == "response"]
    job.update(training=waves, credit={k: training_metrics([r for r in calls if phase(r) == k])
                                      for k in PHASES},
               finishes=dict(Counter(r["finish"] for r in responses)),
               recovery=sum(s["recovery"] for r in responses for s in r["steps"]),
               answers={a: answers(groups, a) for a in ("stock", "bound")},
               doubles={a: doubles(groups[a], job["labels"]) for a in study.ARMS},
               echo={a: [sum(r["exact"] for k, r in groups[a].items() if k.endswith(s))
                         for s in ("one", "two")] for a in ("raw", "before")})
    return job


def comparison(pairs):
    by_seed, roles = [], [0]*3
    for new, old in pairs:
        now, prev = new["answers"]["bound"], old["answers"]["bound"]
        require(new["seed"] == old["seed"], "pairing")
        for i in range(3):
            roles[i] += now["by_source"][i]
        a, b = (j["doubles"]["bound"] for j in (new, old))
        both = sorted(a["second"].keys() & b["second"].keys())
        effects = [a["second"][k]["target_eos"]-b["second"][k]["target_eos"] for k in both]
        gains = [k for k, v in a["outcomes"].items() if v == "exact" and b["outcomes"][k] != v]
        losses = [k for k, v in b["outcomes"].items() if v == "exact" and a["outcomes"][k] != v]
        by_seed.append(dict(seed=new["seed"], delta=a["exact"]-b["exact"], gained=gains, lost=losses,
                            lost_ordinary=sorted(set(prev["ordinary"])-set(now["ordinary"])),
                            lost_silence=sorted(set(prev["silent"])-set(now["silent"])),
                            n=len(both), paired_margin=med(effects), improved=sum(d > 0 for d in effects)))
    totals = {a: sum(new["doubles"][a]["exact"] for new, _ in pairs) for a in ("bound", "quiet", "roll")}
    checks = dict(improved=sum(r["delta"] > 0 for r in by_seed) >= 2,
                  no_decline=all(r["delta"] >= 0 for r in by_seed), roles=min(roles) > 0,
                  retained=all(not r["lost_ordinary"] and not r["lost_silence"] for r in by_seed),
                  fallback=all(j["answers"]["bound"]["safe"] == 4 for p in pairs for j in p),
                  controls=totals["bound"] > max(totals["quiet"], totals["roll"]))
    return dict(passed=all(checks.values()), checks=checks, by_source=roles, pairs=by_seed)


def decisions(jobs, replication=False):
    panel = transfer if replication else study
    comparisons = (("combined", "reference"),) if replication else COMPARISONS
    index = {(j["condition"], j["seed"]): j for j in jobs}
    require(len(index) == len(jobs) and set(index) ==
            {(m, s) for m in panel.CONDITIONS for s in panel.SEEDS}, "incomplete or duplicated jobs")
    require(all(j[k] == jobs[0][k] for j in jobs for k in ("source", "labels")), "mixed sources")
    result = {a: comparison([(index[a, s], index[b, s]) for s in panel.SEEDS]) for a, b in comparisons}
    contrasts = {}
    for seed in (() if replication else panel.SEEDS):
        values = {m: index[m, seed]["doubles"]["bound"]["exact"] for m in study.CONDITIONS}
        r, c, f, b = (values[m] for m in ("reference", "credit", "focus", "combined"))
        contrasts[str(seed)] = dict(credit=c-r, credit_given_focus=b-f, focus=f-r,
                                    focus_given_credit=b-c, interaction=b-c-f+r)
    return dict(comparisons=result, contrasts=contrasts, installation=False)


def read(paths, replication=False):
    logs = [parse(p.read_text(encoding="utf-8")) for p in paths]
    jobs = [audit(raw, replication) for raw in logs]
    decision = decisions(jobs, replication)
    return dict(decision=decision, jobs=sorted(jobs, key=lambda j: j["tag"])), logs
