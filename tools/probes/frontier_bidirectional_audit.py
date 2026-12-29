"""03.3.3 receipt audit. Pure Python, no replay of training or hidden states."""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median

from tools.probes.frontier_bidirectional import ARMS
from tools.probes.frontier_bidirectional_panel import (
    DIRECTIONS, NEGATIVES, PHASES, SEEDS, WORDS, panel, schedule)
from tools.probes.frontier_geometry_audit import finite_nonneg, keyed, one, require
from tools.probes.frontier_sparse_audit import PIN, decision

MARK = "FRONTIER0333 "
LAYERS = ("decoder_query", "presented_mesh_input", "l5", "decoder_read")
COUNTS = dict(start=1, labels=1, train=6, lexical=52, case=320, repeat=16,
              geometry=80, panel=8, block=2, negative=6, end=1)
PHYSICAL = ("output", "decisions", "ticks", "frames", "ca3", "eventless", "eventful")


def parse(text):
    return [json.loads(line.split(MARK, 1)[1]) for line in text.splitlines() if MARK+"{" in line]


def physical(r):
    ids, ticks, frames = r["decisions"], r["ticks"], r["frames"]
    require(type(ticks) is int and ticks > 0 and type(r["eventful"]) is bool
            and isinstance(r["output"], str) and isinstance(ids, list)
            and all(type(t) is int and 0 <= t <= 50256 for t in ids), "invalid observation")
    require(frames and len(frames) <= ticks and all(type(t) is int for t in frames)
            and frames == list(range(frames[0], frames[-1]+1)), "clock")
    require(type(r["eventless"]) is int and r["eventless"] in (0, 1)
            and 1 <= len(ids)+r["eventless"] <= 2 and r["eventful"] == bool(ids)
            and 50256 not in ids[:-1] and (not ids or ids[-1] != 50256 or not r["eventless"]),
            "inconsistent event history")


def scored(r, target):
    physical(r)
    decision(r, target, 2)
    rank = r["rank"]
    require(rank["eventful"] is r["eventful"] and r["target"] == rank["target"] == target
            and rank["position"] == 0 and rank["prefix"] == []
            and rank["full_vocabulary_count"] == 50257 and
            re.fullmatch("[0-9a-f]{64}", rank["feature_sha256"]), "first decision")
    if r["eventful"]:
        require(type(rank["rank"]) is int and 1 <= rank["rank"] <= rank["worst_rank"] <= 50257
                and math.isfinite(rank["margin"]) and finite_nonneg(rank["nll"])
                and ((rank["rank"] == 1) == (rank["margin"] >= 0))
                and rank["winner"] == r["decisions"][0]
                and (rank["margin"] <= 0 or rank["winner"] == target), "invalid rank")
    else:
        require(all(rank[k] is None for k in ("rank", "nll", "margin")), "eventless score")


def distances(ds, observed):
    require(set(ds) == set(LAYERS), "missing distance")
    for layer, d in ds.items():
        if layer == "decoder_read":
            require((d is not None) == observed, "missing or fabricated physical read")
        if d is not None:
            require(finite_nonneg(d) and d <= 2, "invalid cosine distance")


def lexical(rows, words, labels):
    out = {}
    for arm in ("stock", "dual"):
        subset = [r for r in rows if r["stage"] == "lexical" and r["arm"] == arm]
        patterns = [(w, i) for w in words for i in (0, 2)]
        require(Counter((r["word"], r["variant"]) for r in subset) == Counter(patterns),
                "lexical panel")
        for r in subset:
            w, i = r["word"], r["variant"]
            scored(r, labels[w])
            require(r["active"] is False, "lexical intervention")
            data = {k: r[k] for k in (*PHYSICAL, "rank", "exact", "target")}
            if arm == "stock":
                out[w, i] = data
            else:
                require(data == out[w, i], "lexical drift")
    return out


def audit_row(r, t, labels, lex):
    require(r["prompt"] == t.prompt and r["foil"] == labels[t.foil], "prompt or foil mismatch")
    scored(r, labels[t.target])
    if r["eventful"]:
        require(type(r["gap"]) in (int, float) and math.isfinite(r["gap"])
                and r["gap"] >= r["rank"]["margin"]-1e-4, "invalid post-hoc gap")
    else:
        require(r["gap"] is None, "eventless gap")
    for k, w in (("to_target", t.target), ("to_foil", t.foil)):
        distances(r[k], r["eventful"] and lex[w, 2]["eventful"])
    arm, info = r["arm"], r["route"]
    cap = {"stock": 0, "query": .25}.get(arm, .5)
    require(finite_nonneg(r["base_norm"]) and r["base_norm"] > 0
            and math.isclose(r["base_norm"], r["query_norm"], rel_tol=1e-6, abs_tol=1e-8)
            and finite_nonneg(r["residual"]) and r["residual"] <= cap+1e-10
            and r["applied"] is (r["residual"] > 1e-12), "norm or tangent")
    if arm in ("stock", "query"):
        require(info == {"status": arm}, "bad control")
        return
    require(info["status"] in ("addressed", "weak", "multiple", "missing", "ambiguous"),
            "invalid route")
    if info["status"] in ("addressed", "weak"):
        require(info["source"] in DIRECTIONS and info["row"] in (0, 1)
                and all(finite_nonneg(info[k]) and info[k] <= 1+1e-10
                        for k in ("budget", "projected", "delivered"))
                and finite_nonneg(info["reconstruction"]) and info["reconstruction"] <= 1e-10,
                "invalid factorization")
        weak = info["projected"] <= .02 or info["budget"] <= 1e-12
        require(weak == (info["status"] == "weak")
                and math.isclose(info["delivered"], 0 if weak else info["budget"], abs_tol=1e-10),
                "wrong budget")


def check_pair(records):
    stock, q, d, f = records
    require(all((r["base_norm"], r["ca3"]) == (stock["base_norm"], stock["ca3"])
                for r in records), "upstream drift")
    require(d["route"] == f["route"], "route changed with sign")
    if d["route"]["status"] != "addressed":
        require(all(d[k] == f[k] == q[k] for k in (*PHYSICAL, "rank", "residual")), "fallback drift")
    else:
        expected = 2*(q["residual"]**2 + (.25*d["route"]["budget"])**2)
        require(math.isclose(d["residual"]**2+f["residual"]**2, expected, abs_tol=1e-10),
                "unmatched signed energy")


def correct_address(r, t):
    info = r["route"]
    return (info["status"] == "addressed" and info["source"] == t.source
            and info["row"] == t.expected_row)


def alignment(records, layer):
    bins = Counter()
    for r in records:
        a, b = r["to_target"][layer], r["to_foil"][layer]
        if a is None or b is None:
            bins["missing"] += 1
        elif abs(a-b) <= 1e-10:
            bins["tied"] += 1
        else:
            bins["target" if a < b else "foil"] += 1
    return dict(bins)


def summary(cases, trials, ready):
    rows = [cases[t.key] for t in trials]
    covered = [cases[t.key] for t in trials if t.target in ready and t.foil in ready]
    ranks = [r["rank"]["rank"] for r in rows if r["eventful"]]
    errors = Counter()
    for r in rows:
        if r["exact"]:
            continue
        if not r["eventful"]:
            errors["no_first"] += 1
        elif r["decisions"][0] == r["target"]:
            errors["termination"] += 1
        elif r["decisions"][0] == r["foil"]:
            errors["foil"] += 1
        else:
            errors["other"] += 1
    return dict(total=len(rows), exact=sum(r["exact"] for r in rows), observed=len(ranks),
                ticks=sum(r["ticks"] for r in rows), absent=sum(r["eventless"] for r in rows),
                median_rank=median(ranks) if ranks else None, errors=dict(errors),
                addressed=sum(correct_address(cases[t.key], t) for t in trials),
                positive=sum(r["gap"] is not None and r["gap"] > 0 for r in rows),
                ready=len(covered), ready_exact=sum(r["exact"] for r in covered),
                alignment={layer: alignment(rows, layer) for layer in LAYERS})


def key(t, swap, order):
    return f"{t.family}.{swap}.{order}.{t.source}.{t.focus}"


def relational(cases, trials, ready):
    """Test both independently asked directions of each factual edge."""
    related = [t for t in trials if t.source == "left"]
    reciprocal = [t.key for t in related if cases[t.key]["exact"] and cases[t.mate]["exact"]]
    scenes = {t.key.rsplit(".", 2)[0] for t in trials}
    complete = sum(all(cases[t.key]["exact"] for t in trials if t.key.startswith(s+"."))
                   for s in scenes)
    fixed = [t for t in trials if not t.swap]
    stable = [t for t in trials if not t.order]
    both = sum(cases[t.key]["exact"] and cases[key(t, 1, t.order)]["exact"] for t in fixed)
    drift = sum(cases[t.key]["decisions"] != cases[key(t, t.swap, 1)]["decisions"] for t in stable)
    return dict(reciprocal=len(reciprocal), pairs=len(related), reciprocal_keys=reciprocal,
                complete=complete, scenes=len(scenes), both_swaps=both, order_changes=drift,
                directions={s: summary(cases, [t for t in trials if t.source == s], ready)
                            for s in DIRECTIONS}, all=summary(cases, trials, ready))


def geometry(rows, trials, cases):
    anchors = [t for t in trials if not t.swap and not t.order]
    measurements = keyed([r for r in rows if r["stage"] == "geometry"],
                         [t.key for t in anchors], "key")
    for t in anchors:
        for field, peer in (("reorder", key(t, 0, 1)), ("swap", key(t, 1, 0)),
                            ("both", key(t, 1, 1)), ("inverse", t.mate)):
            distances(measurements[t.key][field], cases[t.key]["eventful"] and cases[peer]["eventful"])
    out = {}
    for layer in LAYERS:
        report = {}
        for field in ("swap", "reorder", "both", "inverse"):
            ds = [m[field][layer] for m in measurements.values() if m[field][layer] is not None]
            report[field] = dict(n=len(ds), median=median(ds) if ds else None)
        paired = [(m["reorder"][layer], m["swap"][layer]) for m in measurements.values()]
        available = [(x, y) for x, y in paired if x is not None and y is not None]
        report.update(pairs=len(paired), available=len(available),
                      closer=sum(x+1e-10 < y for x, y in available))
        out[layer] = report
    return out


def contrast(dual, control, trials):
    keys = [t.key for t in trials]
    joint = [k for k in keys if dual[k]["eventful"] and control[k]["eventful"]]
    deltas = [dual[k]["rank"]["margin"]-control[k]["rank"]["margin"] for k in joint]
    return dict(total=len(keys), gained=[k for k in keys if dual[k]["exact"] and not control[k]["exact"]],
                lost=[k for k in keys if not dual[k]["exact"] and control[k]["exact"]],
                joint=len(joint), improved=sum(d > 0 for d in deltas),
                worse=sum(d < 0 for d in deltas), median=median(deltas) if deltas else None)


def orientation(data, trials):
    """Descriptive sign check on paired full-vocabulary physical reads.

    Positive gaps in both assignments require the model to change which
    word it prefers for the same cue in the same clause order.
    """
    base = [t for t in trials if not t.swap]
    out = {}
    for arm in ARMS:
        paired = [(data[arm][t.key]["gap"], data[arm][key(t, 1, t.order)]["gap"]) for t in base]
        available = [(x, y) for x, y in paired if x is not None and y is not None]
        out[arm] = dict(planned=len(base), available=len(available),
                        both=sum(x > 0 and y > 0 for x, y in available),
                        neither=sum(x < 0 and y < 0 for x, y in available))
    effects = {}
    for arm in ("query", "flipped"):
        diffs = [(data["dual"][t.key]["gap"], data[arm][t.key]["gap"]) for t in trials]
        delta = [a-b for a, b in diffs if a is not None and b is not None]
        effects[arm] = dict(available=len(delta), positive=sum(v > 0 for v in delta),
                            negative=sum(v < 0 for v in delta),
                            median=median(delta) if delta else None)
    return dict(pairs=out, effects=effects)


def phase_report(rows, phase, labels):
    words, trials = PHASES[phase], list(panel(phase))
    train = keyed([r for r in rows if r["stage"] == "train"], (1, 2, 3), "wave")
    require(all(r["presentations"] == len(list(schedule(phase, w))) and
                min(r["mesh"], r["dendritic"], r["ticks"]) > 0 for w, r in train.items()),
            "training receipt")
    block = one(rows, "block")
    require(block["restored"] is True and block["inactive_equal"] is True and
            re.fullmatch("[0-9a-f]{64}", block["owner"]), "block restore")
    lex = lexical(rows, words, labels)
    ready = [w for w in words if lex[w, 0]["exact"] and lex[w, 2]["exact"]]
    hits = [f"{w}.{v}" for w, v in lex if lex[w, v]["exact"]]
    families = sorted({t.family for t in trials})
    data, results = {}, {}
    for arm in ARMS:
        sub = [r for r in rows if r.get("arm") == arm]
        cases = keyed([r for r in sub if r["stage"] == "case"], [t.key for t in trials], "key")
        for t in trials:
            audit_row(cases[t.key], t, labels, lex)
        repeat = keyed([r for r in sub if r["stage"] == "repeat"],
                       [trials[0].key, trials[-1].key], "key")
        require(all(r["exact"] is True for r in repeat.values()), "repeat mismatch")
        receipt = one(sub, "panel")
        group = relational(cases, trials, ready)
        require(receipt["total"] == len(trials) and receipt["exact"] == group["all"]["exact"]
                and receipt["events"] == group["all"]["observed"] and receipt["restored"] is True,
                "panel mismatch")
        group["geometry"] = geometry(sub, trials, cases)
        group["families"] = {f: relational(cases, [t for t in trials if t.family == f], ready)
                             for f in families}
        results[arm], data[arm] = group, cases
    for t in trials:
        check_pair([data[a][t.key] for a in ARMS])
    c = {a: contrast(data["dual"], data[a], trials) for a in ARMS if a != "dual"}
    dual = results["dual"]
    checks = dict(lexical=len(ready) == len(words), events=dual["all"]["observed"] == len(trials),
                  improves=all(dual["reciprocal"] > results[a]["reciprocal"] for a in c),
                  preserves=not c["stock"]["lost"] and not c["query"]["lost"],
                  scenes=all(v["complete"] > 0 for v in dual["families"].values()))
    directional = {s: orientation(data, [t for t in trials if t.source == s]) for s in DIRECTIONS}
    return dict(ready=ready, hits=hits, train=list(train.values()), checks=checks, directional=directional,
                arms=results, paired=c), data


def negative_control(rows):
    controls = keyed([r for r in rows if r["stage"] == "negative"], NEGATIVES, "key")
    report = {}
    for key, r in controls.items():
        physical(r)
        physical(r["base"])
        status = r["route"]["status"]
        expected = "stock" if status == "unsupported" else "query"
        require(r["prompt"] == NEGATIVES[key] and r["baseline"] == expected, "negative baseline")
        equal = all(r[k] == r["base"][k] for k in PHYSICAL)
        require(not r["same"] or equal, "false fallback parity")
        safe = status in ("unsupported", "missing", "ambiguous", "multiple") and r["same"] and equal
        report[key] = dict(safe=safe, status=status, active=r["active"], event=r["eventful"])
    return report


def audit(rows, seed):
    require(Counter(r["stage"] for r in rows) == COUNTS, "incomplete receipt count")
    start, end = one(rows, "start"), one(rows, "end")
    source = start["source"]
    require(start["seed"] == seed == end["seed"] and start["vocab"] == 50257
            and start["shape"] == [4, 256] and start["pin"] == PIN
            and start["phases"] == list(PHASES) and start["arms"] == list(ARMS)
            and source["source_checkout_tracked_dirty"] is False
            and re.fullmatch("[0-9a-f]{40}", source["source_checkout_sha"]), "source or panel")
    require(end["restored"] is True and end["installed"] is False and end["total"] == 320, "end")
    labels = one(rows, "labels")["mapping"]
    require(set(labels) == set(WORDS) and len(set(labels.values())) == len(WORDS)
            and all(type(t) is int and 0 <= t < 50256 for t in labels.values()), "label map")
    phases, data = {}, {}
    for phase in PHASES:
        subset = [r for r in rows if r.get("phase") == phase]
        phases[phase], data[phase] = phase_report(subset, phase, labels)
    retained = {a: contrast(data["expanded"][a], data["small"][a], list(panel("small")))
                for a in ARMS}
    negative = negative_control(rows)
    qualified = all(p["checks"]["lexical"] for p in phases.values())
    passed = (all(all(p["checks"].values()) for p in phases.values()) and
              not retained["dual"]["lost"] and all(n["safe"] for n in negative.values()))
    return dict(seed=seed, source=source, labels=labels, phases=phases, retained=retained,
                negative=negative, qualified=qualified, passed=passed)


def combine(jobs):
    require([j["seed"] for j in jobs] == list(SEEDS), "expected four distinct seeds in order")
    for k in ("source_checkout_sha", "runtime_source_sha256", "diagnostic_source_sha256"):
        require(jobs[0]["source"][k] and len({j["source"][k] for j in jobs}) == 1, "source mismatch")
    require(all(j["labels"] == jobs[0]["labels"] for j in jobs), "label mismatch")
    qualified = [j for j in jobs if j["qualified"]]
    return dict(jobs=jobs, qualified=[j["seed"] for j in qualified],
                advance=len(qualified) >= 2 and all(j["passed"] for j in qualified),
                install_authorized=False)


def read(paths):
    logs = [parse(p.read_text(encoding="utf-8")) for p in paths]
    return logs, combine([audit(rows, seed) for rows, seed in zip(logs, SEEDS, strict=True)])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("logs", nargs=4, type=Path)
    print(json.dumps(read(cli.parse_args().logs)[1], sort_keys=True, indent=2, allow_nan=False))
