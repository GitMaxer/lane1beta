"""Recompute 03.3.1 outcomes from two aggregate native logs, without Torch.

Checks completeness, physical availability, arithmetic and consistency. It
does not reconstruct latent vectors or certify the provenance of a log.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

from tools.probes.frontier_geometry_audit import (
    A_KEYS, STAGES, audit_distance, audit_pair, finite_nonneg, keyed, one, require)
from tools.probes.frontier_sparse_replay import verify_parity, tensor_profile
from tools.probes.frontier_sparse_events import ARMS, GROUPS, PAIRS, PANEL, VIEWS

PIN = "7a30b5f6a17fd754ae465d53cf2972f32e7eccf7"
IDS = {"black": 2042, "white": 2330}
LAYERS = ("raw_prompt", "prepared_query", "decoder_query", "l5", "decoder_read")
TOTALS = dict(start=1, A=24, train=3, acquisition=1, case=96, pair=144,
              parity=240, repeat=8, panel=4, end=1)
LOOKUP = {"correct", "wrong", "ambiguous", "weak", "missing_code"}
MARK = "FRONTIER0331 "


def parse(text):
    rows = []
    for line in text.splitlines():
        if MARK+"{" in line:
            rows.append(json.loads(line.split(MARK, 1)[1]))
    return rows


def decision(r, target, max_tokens):
    ids, missing = r["decisions"], r["eventless"]
    require(type(missing) is int and 0 <= missing <= max_tokens, "invalid absence count")
    require(isinstance(ids, list) and len(ids) <= max_tokens
            and all(type(t) is int and 0 <= t < 50257 for t in ids), "invalid decisions")
    require(type(r["ticks"]) is int and r["ticks"] > 0 and isinstance(r["output"], str),
            "missing physical time or output")
    require(r["exact"] is (ids == [target, 50256] and not missing), "exact+EOS mismatch")


def audit_a(rows):
    panels = {}
    for phase, arm in (("fresh", "stock"), ("post", "stock"), ("post", "bound")):
        panel = keyed([r for r in rows if r["stage"] == "A" and
                       (r["phase"], r["arm"]) == (phase, arm)], A_KEYS, "key")
        for key, r in panel.items():
            decision(r, IDS[key.split("-")[-1]], 3)
            require(r["restore"] is True and r["applied"] is False, "A no-op or restore")
            if arm == "bound":
                old = panels["poststock"][key]
                require(all(r[k] == old[k] for k in ("decisions", "ticks", "eventless", "output")),
                        "bound changed A control")
        panels[phase+arm] = panel
    hits = {k: {n for n, r in panel.items() if r["exact"]} for k, panel in panels.items()}
    new = hits["poststock"] - hits["freshstock"]
    gate = len(hits["poststock"]) == 8 and any("heldout" in k for k in new)
    g = one(rows, "acquisition")
    require(g["qualified"] is gate and g["fresh"] == len(hits["freshstock"])
            and g["post"] == len(hits["poststock"]), "false qualification")
    return dict(qualified=gate, **{k: len(v) for k, v in hits.items()})


def audit_capture(r, key, prompt, color, arm, base):
    require(r["prompt"] == prompt and r["target"] == IDS[color], "changed prompt or target")
    decision(r, IDS[color], 2)
    rank, available, frames = r["rank"], r["eventful"], r["frames"]
    require(type(available) is bool and rank["eventful"] is available
            and rank["target"] == IDS[color] and rank["full_vocabulary_count"] == 50257,
            "vocab/target/event mismatch")
    require(bool(frames) and frames == list(range(frames[0], frames[-1]+1))
            and len(frames) <= r["ticks"], "physical frames")
    if available:
        require(type(rank["rank"]) is int and 1 <= rank["rank"] <= 50257
                and math.isfinite(rank["margin"]) and finite_nonneg(rank["nll"]),
                "invalid rank")
    else:
        require(all(rank[k] is None for k in ("rank", "nll", "margin"))
                and r["eventless"] > 0, "fabricated eventless score")
    cap = {"stock": 0, "query": .25, "bound": .5, "crossed": .5}[arm]
    require(finite_nonneg(r["residual"]) and r["residual"] <= cap+1e-9
            and r["applied"] is (r["residual"] > 1e-12), "residual contract")
    info = r["route"]
    if arm == "stock":
        require(info == {"status": "stock"} and r["stock_delta"] is None, "invalid baseline")
        return
    require(info["status"] in ("addressed", "unresolved", "unsupported"), "unknown route")
    if info["status"] == "addressed":
        require(info["selected_row"] in (0, 1) and info["links"] == 4
                and finite_nonneg(info["term_norm"]) and info["term_norm"] <= 1+1e-9, "bad links")
    require(base["ca3"] == r["ca3"] and base["poles"] == r["poles"], "changed selection")
    require(set(r["stock_delta"]) == set(STAGES[3:]), "missing paired stage")
    for s, d in r["stock_delta"].items():
        audit_distance(d, s != "decoder_read" or (available and base["eventful"]))
        if s == "decoder_query":
            require(math.isclose(d["norm_a"], d["norm_b"], rel_tol=1e-6, abs_tol=1e-8),
                    "unnormalized query")
        if not r["applied"] and d["available"]:
            require(d["exact"], "inactive geometry drift")
    if not r["applied"]:
        require(all(r[k] == base[k] for k in ("decisions", "ticks", "rank")), "inactive drift")


def summarize_pairs(pairs, cases):
    result = {}
    for kind in ("assignment", "para", "focus", "joint"):
        subset = [p for k, p in pairs.items() if k.split(".")[1] == kind]
        layer = {}
        for name in STAGES:
            ds = [x["layers"][name] for x in subset]
            vals = [d["relative_l2"] for d in ds if d["relative_l2"] is not None]
            layer[name] = dict(available=sum(d["available"] for d in ds),
                               collision=sum(d["exact"] is True for d in ds),
                               median=median(vals) if vals else None)
        both = sum(cases[p["left"]]["exact"] and cases[p["right"]]["exact"] for p in subset)
        positive = None if kind == "para" else sum(
            p["opposing_margin_bound"]["available"] and p["opposing_margin_bound"]["minimum"] > 0
            for p in subset)
        result[kind] = dict(total=len(subset), exact_both=both, positive=positive, layers=layer)
    ordered = []
    for g, i in itertools.product(GROUPS, (0, 1)):
        a, b = [pairs[f"{g}.{k}.{i}"]["layers"]["decoder_read"]["relative_l2"]
                for k in ("para", "assignment")]
        if a is not None and b is not None:
            ordered.append(a < b)
    result["strict_order"] = dict(observed=len(ordered), closer=sum(ordered), total=8)
    return result


def summarize_parity(rows):
    pending = set(itertools.product(itertools.combinations(GROUPS, 3), LAYERS, VIEWS))
    counts = {s: {v: Counter() for v in VIEWS} for s in LAYERS}
    for r in rows:
        layer, view, bins = r["layer"], r["view"], r["counts"]
        k = (tuple(r["axes"]), layer, view)
        require(k in pending, "duplicate/unplanned parity row")
        pending.remove(k)
        require(set(bins) <= LOOKUP and all(type(v) is int and v >= 0 for v in bins.values())
                and sum(bins.values()) == 24, "invalid parity denominator")
        counts[layer][view].update(bins)
    require(not pending, "missing parity rows")
    return counts


def contrast(candidate, control):
    require(set(candidate) == set(control), "unpaired comparison")
    support = [k for k in candidate if candidate[k]["eventful"] and control[k]["eventful"]]
    deltas = [candidate[k]["rank"]["margin"] - control[k]["rank"]["margin"] for k in support]
    return dict(gained=sorted(k for k in candidate if candidate[k]["exact"] and not control[k]["exact"]),
                lost=sorted(k for k in candidate if control[k]["exact"] and not candidate[k]["exact"]),
                changed=sum(candidate[k]["decisions"] != control[k]["decisions"] for k in candidate),
                margin_n=len(support), median_margin_delta=median(deltas) if deltas else None)


def audit(rows, seed):
    require(Counter(r["stage"] for r in rows) == TOTALS, "incomplete or duplicate evidence")
    start, end = one(rows, "start"), one(rows, "end")
    source = start["source"]
    require(start["seed"] == end["seed"] == seed and start["pin"] == PIN
            and start["shape"] == [4, 256] and start["vocab"] == 50257
            and start["cases"] == 24 and start["pairs"] == 36 and start["arms"] == list(ARMS)
            and source["source_checkout_tracked_dirty"] is False and source["source_checkout_sha"],
            "source or panel identity")
    train = [r for r in rows if r["stage"] == "train"]
    require([r["wave"] for r in train] == [1, 2, 3] and all(
        r["presentations"] == 12 and r["ticks"] > 0 and r["mesh"] > 0 and r["dendritic"] > 0
        for r in train), "missing native training")
    a = audit_a(rows)
    require(end["restored"] is True and end["installed"] is False
            and end["qualified"] is a["qualified"] and end["retained"] == a["postbound"]
            and end["total"] == 96 and end["comparisons"] == 144, "terminal receipt")
    groups, raw = {}, {}
    for arm in ARMS:
        subset = [r for r in rows if r.get("arm") == arm]
        cases = keyed([r for r in subset if r["stage"] == "case"], [p[0] for p in PANEL], "key")
        raw[arm] = cases
        for k, prompt, color in PANEL:
            r = cases[k]
            audit_capture(r, k, prompt, color, arm, raw["stock"][k])
            if arm in ("bound", "crossed"):
                require(r["route"] == raw["query"][k]["route"], "route mismatch")
        pairs = keyed([r for r in subset if r["stage"] == "pair"], [p[0] for p in PAIRS], "pair")
        for name, kind, left, right in PAIRS:
            p = pairs[name]
            require((p["kind"], p["left"], p["right"]) == (kind, left, right), "contrast mismatch")
            audit_pair(p, dict(cases[left], target_id=cases[left]["target"]),
                       dict(cases[right], target_id=cases[right]["target"]), kind)
            m = p["opposing_margin_bound"]
            if m and m["available"]:
                require(m["minimum"] == min(m["margin_a"], m["margin_b"]), "wrong minimum")
            if arm != "stock":
                for stage in STAGES[:3]:
                    require(p["layers"][stage] == raw_pairs[name]["layers"][stage], "upstream drift")
        if arm == "stock":
            raw_pairs = pairs
        repeats = keyed([r for r in subset if r["stage"] == "repeat"],
                        [PANEL[0][0], PANEL[7][0]], "key")
        require(all(r["exact"] is True for r in repeats.values()), "unrepeatable")
        p = one(subset, "panel")
        families = {g: sum(r["exact"] for k, r in cases.items() if k.startswith(g+"."))
                    for g in GROUPS}
        require(p["exact"] == sum(families.values()) and p["total"] == 24 and p["restored"] is True
                and p["events"] == sum(r["eventful"] for r in cases.values()), "panel discrepancy")
        parity_rows = [r for r in subset if r["stage"] == "parity"]
        groups[arm] = dict(exact=p["exact"], events=p["events"], family=families,
                           tensor=tensor_profile(pairs),
                           verified_lookups=verify_parity(pairs, parity_rows),
                           applied=sum(r["applied"] for r in cases.values()),
                           routed=sum(r["route"]["status"] == "addressed" for r in cases.values()),
                           ticks=sum(r["ticks"] for r in cases.values()),
                           geometric=summarize_pairs(pairs, cases),
                           lookup=summarize_parity(parity_rows))
    delta = {arm: contrast(raw["bound"], raw[arm]) for arm in ("stock", "query", "crossed")}
    bound = groups["bound"]
    checks = dict(acquired=a["qualified"], retained=a["postbound"] == 8,
                  complete=bound["events"] == 24, one_family=6 in bound["family"].values(),
                  preserves=not delta["stock"]["lost"] and not delta["query"]["lost"],
                  improves=all(bound["exact"] > groups[arm]["exact"] for arm in delta))
    return dict(seed=seed, source=source, controls=a, train=train, groups=groups,
                paired=delta, checks=checks, passed=all(checks.values()))


def cross(first, second):
    require(first["seed"] == 1885 and second["seed"] == 1886, "wrong or repeated seed")
    for k in ("source_checkout_sha", "runtime_source_sha256", "diagnostic_source_sha256"):
        require(first["source"][k] and first["source"][k] == second["source"][k], "source mismatch")
    return dict(jobs=[first, second], qualified=first["passed"] and second["passed"],
                install_authorized=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("logs", nargs=2, type=Path, help="geometry.log in 1885, 1886 order")
    args = cli.parse_args()
    reports = [audit(parse(path.read_text(encoding="utf-8")), seed)
               for path, seed in zip(args.logs, (1885, 1886))]
    print(json.dumps(cross(*reports), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
