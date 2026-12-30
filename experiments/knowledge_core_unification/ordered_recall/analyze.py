"""Reproducible locked endpoints and descriptive localization for Frontier 03.3.7."""
from __future__ import annotations

import csv
import json
from collections import Counter
from statistics import median

import design
import localize
from audit import EOS, exact, matrix, outcome, require

READS = (*design.TURNS, "hold", "unforced", "stock")
EVENTS = tuple(f"{i}.{w}" for i in range(4) for w in (2, 3))


def med(xs):
    a = list(xs)
    return round(median(a), 5) if a else None


def doubles(g):
    return [g[order+event] for event in EVENTS for order in ("AB", "BA")]


def pairset(g):
    return {e for e in EVENTS if all(exact(g[k+e]) for k in ("AB", "BA"))}


def singles(g):
    return {k for k, r in g.items() if len(r["expected"]) == 2 and exact(r)}


def results(g):
    """Fixed denominator, including failed starts and missing physical events."""
    joint = pairset(g)
    ds = doubles(g)
    good = [r for r in ds if r["ids"][:1] == r["expected"][:1]]
    second = [r["paths"][1] for r in good if len(r["paths"]) > 1 and r["paths"][1]["event"]]
    third = [r for r in good if r["ids"][:2] == r["expected"][:2]]
    return dict(A=sum(exact(g[f"A{i}.2"]) for i in range(4)),
                B=sum(exact(g[f"B{i}.2"]) for i in range(4)),
                silent=int(exact(g["silence"])) if "silence" in g else None,
                AB=sum(exact(g["AB"+e]) for e in EVENTS), BA=sum(exact(g["BA"+e]) for e in EVENTS),
                joint=len(joint), both_forms=sum({f"{i}.2", f"{i}.3"} <= joint for i in range(4)),
                complete=sum(f"A{e[0]}.2" in singles(g) and f"B{e[0]}.2" in singles(g) for e in joint),
                first=len(good), second_event=len(second), prefix=len(third),
                exact=sum(map(exact, ds)), ranks=med(p["score"]["rank"] for p in second),
                margin=med(p["score"]["target_eos"] for p in second),
                turns=med(p["turn"] for p in second if "turn" in p),
                cosine=med(p["after"] for p in second if "after" in p),
                terminal=dict(Counter(map(outcome, ds))), paired_keys=sorted(joint))


def gate_row(groups):
    ref = groups["aligned"]
    arms = ("off", "sham")
    wins = [len(pairset(ref))-len(pairset(groups[arm])) for arm in arms]
    losses = sorted(set.union(*(singles(groups[a]) for a in arms))-singles(ref))
    lost_silent = any(exact(groups[a]["silence"]) for a in arms) and not exact(ref["silence"])
    prior = singles(groups["prior"])
    return dict(vs_off=wins[0], vs_sham=wins[1],
                gain=min(wins) > 0, decrease=min(wins) < 0, lost_single=losses,
                lost_silent=lost_silent, prior_A=len(prior), retained_A=len(prior & singles(ref)),
                lost_prior_A=sorted(prior-singles(ref)))


def decision(rows):
    require(len(rows) == 3, "three seeds required")
    reasons = []
    if sum(r["gain"] for r in rows) < 2:
        reasons.append("fewer than two wins over both controls")
    if any(r["decrease"] for r in rows):
        reasons.append("joint decrease on at least one seed")
    if any(r["lost_single"] or r["lost_silent"] for r in rows):
        reasons.append("lost control single or silence")
    if any(r["lost_prior_A"] for r in rows):
        reasons.append("lost prior A")
    return dict(passed=not reasons, failures=reasons)


def teaching(waves):
    bins = {k: [] for k in ("first", "stop", "continue", "terminal")}
    for w in waves:
        for p in w["records"]:
            k = ("first", "stop" if p["target"] == EOS else "continue", "terminal")[p["pos"]]
            bins[k].append(p)
    out = {}
    for k, xs in bins.items():
        events = [p for p in xs if p["event"]]
        out[k] = dict(n=len(xs), events=len(events), ticks=sum(p["ticks"] for p in events),
                      delta=round(sum(p["delta"] for p in events), 5),
                      correct=sum(p["pre"]["winner"] == p["target"] for p in events),
                      eos=sum(p["pre"]["winner"] == EOS for p in events),
                      margin=med(p["pre"]["margin"] for p in events))
    return out


def controls(groups):
    set_a = groups["aligned"]
    changed = groups["swap"]
    revoked = groups["revoke"]
    return dict(
        copy=sum(map(exact, groups["copy"].values())),
        swapped=sum(map(exact, changed.values())),
        unchanged_A_on_swap=sum(changed[f"swap.{i}"]["ids"][:1] == set_a[f"AB{i}.3"]["ids"][:1]
                                and bool(changed[f"swap.{i}"]["ids"]) for i in range(4)),
        correct_A_on_swap=sum(r["ids"][:1] == r["expected"][:1] for r in changed.values()),
        revoked_A=sum(exact(revoked[f"A{i}.2"]) for i in range(4)),
        revoked_B=sum(exact(revoked[f"B{i}.2"]) for i in range(4)),
        revoked_AB=sum(exact(revoked[f"AB{i}.2"]) for i in range(4)),
        revoked_B_changed=sum(revoked[f"B{i}.2"]["ids"] != set_a[f"B{i}.2"]["ids"] for i in range(4)),
        denied=sum(r["ids"] == groups["fallback"][k]["ids"] for k, r in groups["denied"].items()))


def contrasts(groups):
    baseline = doubles(groups["aligned"])
    result = {}
    for arm in ("off", "sham", "small", "small_sham", "hold", "unforced"):
        other = doubles(groups[arm])
        scores, counts = [], Counter()
        for a, b in zip(baseline, other, strict=True):
            counts["gained"] += exact(a) and not exact(b)
            counts["lost"] += not exact(a) and exact(b)
            if a["ids"][:1] != a["expected"][:1] or min(len(r["paths"]) for r in (a, b)) < 2:
                continue
            x, y = a["paths"][1], b["paths"][1]
            if not (x["event"] and y["event"]):
                continue
            counts["changed_winner"] += x["winner"] != y["winner"]
            counts["changed_feature"] += x["feature"] != y["feature"]
            scores.append(x["score"]["target_eos"]-y["score"]["target_eos"])
        result[arm] = dict(matched=len(scores), median_margin_delta=med(scores), **counts)
    return result


def summarize(j):
    groups, waves = j["groups"], j["waves"]
    rows = [r for g in groups.values() for r in g.values()]
    return dict(seed=j["seed"], mode=j["mode"], owner=j["owner"], initial=j["init"],
                source=j["start"]["source"], labels=j["labels"],
                registered=j["registered"], training_ticks=sum(w["ticks"] for w in waves),
                response_ticks=sum(r["ticks"] for r in rows),
                finishes=dict(Counter(r["finish"] for r in rows)),
                statuses=dict(Counter(t["status"] for w in waves for t in w["traces"])),
                late_traces=dict(Counter(s["trace"] for r in groups["aligned"].values()
                                         for s in r["sources"] if "trace" in s)),
                teaching=teaching(waves), late_teaching=teaching(waves[-4:]),
                arms={k: results(groups[k]) for k in READS}, controls=controls(groups),
                timing={arm: localize.timing(groups, arm) for arm in ("hold", "unforced")},
                source_change=localize.source_change(groups),
                localization={arm: dict(continuation=localize.second_detail(groups[arm], j["labels"]),
                                       single_double=localize.collapse(groups[arm])) for arm in READS},
                contrasts=contrasts(groups), comparison=gate_row(groups))


def archive(jobs):
    summary = [summarize(jobs[seed, mode]) for mode in design.TEACH for seed in design.SEEDS]
    return dict(runs=summary, primary=decision([r["comparison"] for r in summary if r["mode"] == "focus"]),
                matched_initials={str(s): jobs[s, "focus"]["init"] == jobs[s, "native_mix"]["init"]
                                  for s in design.SEEDS})


def write_csv(jobs, folder, name="responses.csv"):
    cols = ("seed", "mode", "block", "key", "prompt", "expected", "ids", "output", "finish", "ticks",
            "outcome", "receipt")
    with (folder/name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for (seed, mode), j in sorted(jobs.items()):
            for g in j["groups"].values():
                for r in g.values():
                    writer.writerow(dict(r, seed=seed, mode=mode, outcome=outcome(r),
                                         ids=json.dumps(r["ids"]), expected=json.dumps(r["expected"])))
