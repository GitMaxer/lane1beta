"""Audit 03.3.2 receipts without importing Torch or the organism.

Run with four geometry.log files in seed order. The completeness checks
operate on logged data, not a reconstruction of private activity vectors.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median

from tools.probes.frontier_factor_geometry import summarize, unpack
from tools.probes.frontier_factor_panel import (
    ARMS, CASES, FAMILIES, CELLS, LAYERS, SLOTS, SEEDS)
from tools.probes.frontier_geometry_audit import finite_nonneg, keyed, one, require
from tools.probes.frontier_sparse_audit import PIN, IDS, audit_a, decision

MARK = "FRONTIER0332 "
COUNTS = dict(start=1, labels=1, A=24, train=3, acquisition=1, case=240,
              repeat=10, geometry=40, panel=5, end=1)
SPLITS = dict(original=CASES[:24], transfer=CASES[24:36], primary=CASES[:36],
              stress=CASES[36:], red=[c for c in CASES[36:] if c[2] == "red"],
              familiar=[c for c in CASES[36:] if c[2] != "red"])


def parse(text):
    return [json.loads(line.split(MARK, 1)[1]) for line in text.splitlines() if MARK+"{" in line]


def controls(rows):
    a = [r for r in rows if r["stage"] == "A"]
    require(all((r["phase"], r["arm"]) in (("fresh", "stock"), ("post", "stock"),
                                           ("post", "factor")) for r in a), "A phases")
    # The 03.3.1 helper calls its third, inactive panel 'bound'.
    checks = audit_a([dict(r, arm="bound") if r.get("arm") == "factor" else r
                      for r in rows if r["stage"] in ("A", "acquisition")])
    checks["postfactor"] = checks.pop("postbound")
    return checks


def audit_case(r, key, prompt, target, base):
    require(r["prompt"] == prompt and r["key"] == key and r["target"] == target,
            "changed case or target")
    decision(r, target, 2)
    rank, event, frames = r["rank"], r["eventful"], r["frames"]
    require(type(event) is bool and rank["eventful"] is event and rank["target"] == target
            and rank["full_vocabulary_count"] == 50257 and rank["position"] == 0
            and rank["prefix"] == [] and re.fullmatch("[0-9a-f]{64}", rank["feature_sha256"]),
            "first-event receipt")
    require(frames and len(frames) <= r["ticks"]
            and frames == list(range(frames[0], frames[-1]+1)), "clock")
    if event:
        require(type(rank["rank"]) is int and 1 <= rank["rank"] <= rank["worst_rank"] <= 50257
                and math.isfinite(rank["margin"]) and finite_nonneg(rank["nll"])
                and ((rank["rank"] == 1) == (rank["margin"] >= 0))
                and (rank["margin"] <= 0 or rank["winner"] == target), "invalid rank")
    else:
        require(r["eventless"] > 0 and not r["decisions"] and
                all(rank[k] is None for k in ("rank", "nll", "margin")), "eventless rank")
    require(finite_nonneg(r["query_norm"]) and math.isclose(r["base_norm"], r["query_norm"],
            rel_tol=1e-6, abs_tol=1e-8), "changed query magnitude")
    arm, info = r["arm"], r["route"]
    cap = {"stock": 0, "query": .25}.get(arm, .5)
    require(finite_nonneg(r["residual"]) and r["residual"] <= cap+1e-10
            and r["applied"] is (r["residual"] > 1e-12), "residual cap")
    require(all(r[k] == base[k] for k in ("ca3", "poles", "base_norm")), "upstream drift")
    if not r["applied"]:
        require(all(r[k] == base[k] for k in ("decisions", "rank", "ticks", "output")),
                "inactive drift")
    if arm == "stock":
        require(info == {"status": "stock"}, "invalid stock")
        return
    require(info["status"] in ("addressed", "unresolved", "weak_value", "degenerate_value"),
            "unexpected frame")
    if info["status"] in ("addressed", "weak_value"):
        require(info["selected_row"] in (0, 1) and info["links"] == 4 and
                finite_nonneg(info["term_norm"]) and info["term_norm"] <= 1+1e-10,
                "malformed address")
        if arm in ("factor", "reversed"):
            require(all(finite_nonneg(info[k]) and info[k] <= 1+1e-10
                        for k in ("id_norm", "value_norm", "projected", "budget", "delivered"))
                    and finite_nonneg(info["reconstruction"]) and info["reconstruction"] <= 1e-10
                    and info["budget"] <= info["term_norm"]+1e-10
                    and info["projected"] <= info["value_norm"]+1e-10,
                    "invalid factor geometry")
            weak = info["projected"] <= .02 or info["budget"] <= 1e-12
            require(weak == (info["status"] == "weak_value") and
                    math.isclose(info["delivered"], 0 if weak else info["budget"], abs_tol=1e-10),
                    "unmatched event budget")


def check_paired(panel):
    for key, _, _ in CASES:
        q, b, f, rev = [panel[arm][key] for arm in ARMS[1:]]
        require(q["route"] == b["route"] and f["route"] == rev["route"], "route mismatch")
        if f["route"]["status"] != "degenerate_value":
            for k in ("selected_row", "links", "term_norm", "matches"):
                require(q["route"].get(k) == f["route"].get(k), "changed address")
        if f["route"]["status"] != "addressed":
            require(all(v[k] == q[k] for v in (f, rev)
                        for k in ("decisions", "rank", "ticks", "output", "residual")),
                    "failed question fallback")
        else:
            # ||Q+P||² + ||Q-P||² = 2||Q||² + 2||P||² for the delivered tangents.
            observed = f["residual"]**2 + rev["residual"]**2
            expected = 2*(q["residual"]**2 + (.25*f["route"]["budget"])**2)
            require(math.isclose(observed, expected, abs_tol=1e-10), "signed residual mismatch")


def paired(panel, cases):
    result = {}
    chosen = panel["factor"]
    for arm in ARMS:
        if arm == "factor":
            continue
        control = panel[arm]
        keys = [k for k, _, _ in cases]
        ds = [chosen[k]["rank"]["margin"] - control[k]["rank"]["margin"]
              for k in keys if chosen[k]["eventful"] and control[k]["eventful"]]
        result[arm] = dict(gained=[k for k in keys if chosen[k]["exact"] and not control[k]["exact"]],
                           lost=[k for k in keys if control[k]["exact"] and not chosen[k]["exact"]],
                           joint_events=len(ds), median_delta=median(ds) if ds else None,
                           improved=sum(d > 0 for d in ds), worse=sum(d < 0 for d in ds))
    return result


def behavior(records, cases):
    selected = [records[k] for k, _, _ in cases]
    def correct_row(key):
        _, view, focus = key.split(".")
        return int(focus) ^ int(view == "para")
    return dict(total=len(selected), exact=sum(r["exact"] for r in selected),
                events=sum(r["eventful"] for r in selected),
                addressed=sum(r["route"]["status"] == "addressed" for r in selected),
                correct_key=sum(r["route"].get("selected_row") == correct_row(r["key"])
                                for r in selected),
                ticks=sum(r["ticks"] for r in selected),
                no_event=sum(r["eventless"] for r in selected),
                family=dict(Counter(r["key"].split(".")[0] for r in selected if r["exact"])))


def geometry(rows, cases, stock, arm):
    groups = keyed([r for r in rows if r["stage"] == "geometry"], FAMILIES, "group")
    layers = LAYERS + (SLOTS if arm == "factor" else ())
    tables = {k: {} for k in layers}
    for group, row in groups.items():
        require(set(row["layers"]) == set(layers), "missing layer")
        selected = [cases[group+"."+cell] for cell in CELLS]
        for k, distances in row["layers"].items():
            support = None
            if k == "decoder_read":
                support = [c["eventful"] for c in selected]
            if k in SLOTS:
                support = [c["route"]["status"] in ("addressed", "weak_value") for c in selected]
            if stock and k in ("raw_prompt", "prepared_query"):
                require(stock[group]["layers"][k] == distances, "input changed across arms")
            tables[k][group] = unpack(distances, support)
    return {k: summarize(t) for k, t in tables.items()}, groups


def gate(a, groups, contrasts):
    core = groups["factor"]["primary"]
    return dict(acquired=a["qualified"], retained=a["postfactor"] == 8,
                complete=core["events"] == 36,
                improves=all(core["exact"] > groups[k]["primary"]["exact"] for k in contrasts),
                preserves=not any(contrasts[k]["lost"] for k in ("stock", "query", "bound")),
                new_family=any(core["family"].get(k) == 6 for k in FAMILIES[4:6]))


def audit(rows, seed):
    require(Counter(r["stage"] for r in rows) == COUNTS, "incomplete or duplicated evidence")
    start, end = one(rows, "start"), one(rows, "end")
    source = start["source"]
    require(start["seed"] == seed == end["seed"] and start["pin"] == PIN
            and start["arms"] == list(ARMS) and start["families"] == list(FAMILIES)
            and start["cases"] == 48 and start["shape"] == [4, 256] and start["vocab"] == 50257
            and source["source_checkout_tracked_dirty"] is False
            and re.fullmatch("[0-9a-f]{40}", source["source_checkout_sha"]), "bad source or design")
    labels = one(rows, "labels")["mapping"]
    require(set(labels) == {"black", "white", "red"} and len(set(labels.values())) == 3
            and all(labels[k] == v for k, v in IDS.items())
            and type(labels["red"]) is int and 0 <= labels["red"] < 50256, "color map")
    train = [r for r in rows if r["stage"] == "train"]
    require([r["wave"] for r in train] == [1, 2, 3] and all(
        r["presentations"] == 12 and min(r["mesh"], r["dendritic"], r["ticks"]) > 0
        for r in train), "missing native training")
    a = controls(rows)
    require(end["restored"] is True and end["installed"] is False and
            end["total"] == 240 and end["families"] == 40 and
            end["qualified"] is a["qualified"] and end["retained"] == a["postfactor"],
            "end receipt")
    panel, groups, geo, stock = {}, {}, {}, None
    for arm in ARMS:
        subset = [r for r in rows if r.get("arm") == arm]
        cases = keyed([r for r in subset if r["stage"] == "case"], [p[0] for p in CASES], "key")
        panel[arm] = cases
        for k, prompt, color in CASES:
            audit_case(cases[k], k, prompt, labels[color], panel["stock"][k])
        repeats = keyed([r for r in subset if r["stage"] == "repeat"],
                        [CASES[0][0], CASES[31][0]], "key")
        require(all(r["exact"] is True for r in repeats.values()), "repeat mismatch")
        receipt = one(subset, "panel")
        require(receipt["total"] == 48 and receipt["restored"] is True
                and all(receipt[k] == sum(r[v] for r in cases.values())
                        for k, v in (("exact", "exact"), ("events", "eventful"))),
                "panel mismatch")
        groups[arm] = {k: behavior(cases, prompts) for k, prompts in SPLITS.items()}
        geo[arm], raw = geometry(subset, cases, stock, arm)
        if arm == "stock":
            stock = raw
    check_paired(panel)
    contrasts = {k: paired(panel, prompts) for k, prompts in SPLITS.items()}
    checks = gate(a, groups, contrasts["primary"])
    return dict(seed=seed, source=source, labels=labels, controls=a, train=train,
                arms=groups, geometry=geo, paired=contrasts, checks=checks,
                passed=all(checks.values()))


def combine(jobs):
    require([j["seed"] for j in jobs] == list(SEEDS), "expected one log per seed in order")
    for field in ("source_checkout_sha", "runtime_source_sha256", "diagnostic_source_sha256"):
        require(jobs[0]["source"][field] and len({j["source"][field] for j in jobs}) == 1,
                "source mismatch")
    require(all(j["labels"] == jobs[0]["labels"] for j in jobs), "label mismatch")
    qualified = [j for j in jobs if j["checks"]["acquired"]]
    advance = (len(qualified) >= 2 and any(j["seed"] in SEEDS[2:] for j in qualified)
               and all(j["passed"] for j in qualified))
    return dict(jobs=jobs, qualified_A=[j["seed"] for j in qualified], advance=advance,
                install_authorized=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("logs", nargs=4, type=Path)
    args = cli.parse_args()
    result = combine([audit(parse(path.read_text(encoding="utf-8")), seed)
                      for path, seed in zip(args.logs, SEEDS, strict=True)])
    print(json.dumps(result, indent=2, allow_nan=False, sort_keys=True))
