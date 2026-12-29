"""Audit the post-hoc 03.3.3 ablation separately from the fixed decision."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median

from tools.probes.frontier_bidirectional_audit import (
    PHYSICAL, PIN, correct_address, finite_nonneg, keyed, lexical, one, parse, require, scored)
from tools.probes.frontier_bidirectional_panel import DIRECTIONS, PHASES, SEEDS, WORDS, panel
from tools.probes.frontier_bidirectional_tables import ledger
from tools.probes.frontier_echo import ARMS
from tools.probes.frontier_transfer import COHORTS, transfer

TOTALS = dict(start=1, labels=1, train=3, lexical=16, case=64, repeat=8, end=1)


def summary(cases, trials, label_map):
    keyed_trials = {t.key: t for t in trials}
    res = {}
    for direction in DIRECTIONS:
        batch = [t for t in trials if t.source == direction]
        rows = [cases[t.key] for t in batch]
        cues = [label_map[keyed_trials[t.mate].target] for t in batch]
        res[direction] = dict(total=len(rows), exact=sum(r["exact"] for r in rows),
                              first=sum(r["eventful"] for r in rows),
                              absent=sum(r["eventless"] for r in rows),
                              immediate_eos=sum(r["decisions"] == [50256] for r in rows),
                              eos_above_second=sum(r["decisions"] == [50256] and
                                                   r["rank"]["rank"] == r["rank"]["worst_rank"] == 2
                                                   and r["rank"]["margin"] < 0 for r in rows),
                              foil_eos=sum(r["decisions"] == [r["foil"], 50256] for r in rows),
                              copies=sum(r["decisions"][:1] == [cue]
                                         for r, cue in zip(rows, cues, strict=True)),
                              positive=sum(r["gap"] is not None and r["gap"] > 0 for r in rows))
    deficits = [-r["rank"]["margin"] for r in cases.values() if r["decisions"] == [50256]]
    res["stop_lead"] = (dict(n=len(deficits), minimum=min(deficits),
                             median=median(deficits), maximum=max(deficits)) if deficits else None)
    res["addressed"] = sum(correct_address(cases[t.key], t) for t in trials)
    res["pairs"] = sum(cases[t.key]["exact"] and cases[t.mate]["exact"]
                       for t in trials if t.source == "left")
    res["median_rotation"] = median(r["rotation"] for r in cases.values())
    return res


def audit(rows, seed, main=None):
    if seed in COHORTS:
        require(main is None, "replication is independent")
        study = "transfer"
        words, trials = transfer(seed)
    else:
        require(seed in SEEDS and main is not None, "missing matched main run")
        study = "echo"
        words, trials = PHASES["small"], list(panel("small"))
    require(Counter(r["stage"] for r in rows) == TOTALS, "ablation receipt count")
    start, end = one(rows, "start"), one(rows, "end")
    require(start["seed"] == seed == end["seed"] and
            start["study"] == study and start["arms"] == list(ARMS) and start["pin"] == PIN
            and start["shape"] == [4, 256] and start["vocab"] == 50257
            and start["source"]["source_checkout_tracked_dirty"] is False
            and re.fullmatch("[0-9a-f]{40}", start["source"]["source_checkout_sha"])
            and re.fullmatch("[0-9a-f]{64}", end["owner"])
            and end["total"] == 64 and end["restored"] is True and end["installed"] is False,
            "source or restoration mismatch")
    labels = one(rows, "labels")["mapping"]
    require(set(labels) == set(WORDS) and len(set(labels.values())) == len(WORDS)
            and all(type(t) is int and 0 <= t < 50256 for t in labels.values()), "label mismatch")
    if main is not None:
        orig = one(main, "start")
        require(seed == orig["seed"] and labels == one(main, "labels")["mapping"] and
                orig["source"]["runtime_source_sha256"] == start["source"]["runtime_source_sha256"],
                "unmatched main")
    train = keyed([r for r in rows if r["stage"] == "train"], (1, 2, 3), "wave")
    require(all(r["phase"] == "small" and r["presentations"] == 24 and
                min(r["mesh"], r["dendritic"], r["ticks"]) > 0 for r in train.values()), "curriculum")
    lex = lexical(rows, words, labels)
    all_cases, groups = {}, {}
    for arm in ARMS:
        sub = [r for r in rows if r.get("arm") == arm]
        cases = keyed([r for r in sub if r["stage"] == "case"], [t.key for t in trials], "key")
        repeats = keyed([r for r in sub if r["stage"] == "repeat"], [trials[0].key, trials[-1].key], "key")
        require(all(r["exact"] is True for r in repeats.values()), "unstable repeat")
        all_cases[arm] = cases
        for t in trials:
            r = cases[t.key]
            scored(r, labels[t.target])
            ref = all_cases["dual"][t.key]
            require(r["prompt"] == t.prompt and r["foil"] == labels[t.foil]
                    and r["ca3"] == ref["ca3"] and r["route"] == ref["route"]
                    and r["base_norm"] == ref["base_norm"] and r["base_norm"] > 0
                    and math.isclose(r["base_norm"], r["query_norm"], rel_tol=1e-6, abs_tol=1e-8)
                    and finite_nonneg(r["rotation"]) and r["rotation"] <= 2, "delivery mismatch")
            require((r["eventful"] and r["gap"] is not None and math.isfinite(r["gap"])
                     and r["gap"] >= r["rank"]["margin"]-1e-4)
                    or (not r["eventful"] and r["gap"] is None), "invalid pair gap")
            if r["route"]["status"] != "addressed":
                require(all(r[k] == ref[k] for k in PHYSICAL), "fallback drift")
            elif arm == "anti":
                require(math.isclose(r["rotation"]+all_cases["axis"][t.key]["rotation"], 2.,
                                     abs_tol=1e-9), "inconsistent sign inversion")
        groups[arm] = summary(cases, trials, labels)
        groups[arm]["gains"] = sum(r["exact"] and not all_cases["dual"][k]["exact"]
                                  for k, r in cases.items())
        groups[arm]["losses"] = sum(not r["exact"] and all_cases["dual"][k]["exact"]
                                   for k, r in cases.items())
    agreement = matched = None
    if main is not None:
        old = keyed([r for r in main if r["stage"] == "case" and r["phase"] == "small"
                     and r["arm"] == "dual"], [t.key for t in trials], "key")
        agreement = sum(all(old[k][v] == r[v] for v in PHYSICAL)
                        for k, r in all_cases["dual"].items())
        block = one([r for r in main if r.get("phase") == "small"], "block")
        joint = [(r, old[k]) for k, r in all_cases["dual"].items()
                 if r["eventful"] and old[k]["eventful"]]
        matched = dict(owner_digest_equal=block["owner"] == end["owner"], joint=len(joint),
                       same_decisions=sum(old[k]["decisions"] == r["decisions"]
                                          for k, r in all_cases["dual"].items()),
                       same_features=sum(r["rank"]["feature_sha256"] == s["rank"]["feature_sha256"]
                                         for r, s in joint),
                       max_gap_delta=max((abs(r["gap"]-s["gap"]) for r, s in joint), default=None),
                       max_margin_delta=max((abs(r["rank"]["margin"]-s["rank"]["margin"])
                                             for r, s in joint), default=None))
    return dict(seed=seed, source=start["source"], family=trials[0].family, labels=labels,
                matched=matched,
                lexical=sum(q["exact"] for q in lex.values()), arms=groups,
                agreement=agreement, installed=False)


def combine(reports, study):
    require(study in ("echo", "transfer"), "unknown study")
    seeds = SEEDS if study == "echo" else tuple(COHORTS)
    require(tuple(j["seed"] for j in reports) == seeds, "expected four distinct seeds in order")
    for key in ("source_checkout_sha", "runtime_source_sha256", "diagnostic_source_sha256"):
        require(reports[0]["source"][key] and len({j["source"][key] for j in reports}) == 1,
                "mixed sources")
    require(all(j["labels"] == reports[0]["labels"] for j in reports), "label map changed")
    qualified = [j for j in reports if j["lexical"] == 8]
    passes = None
    if study == "transfer":
        passes = (len({j["family"] for j in qualified}) >= 2 and
                  all(j["arms"]["axis"]["pairs"] == 8 and
                      all(j["arms"][a]["pairs"] < 8 for a in ("dual", "mute", "anti"))
                      for j in qualified))
    return dict(study=study, jobs=reports, qualified=[j["seed"] for j in qualified],
                replication=passes, install_authorized=False)


def transfer_prompts(path):
    with path.open("w", newline="", encoding="utf-8") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow(["seed", "case", "prompt", "target", "other", "inverse_question", "expected_row"])
        for seed in COHORTS:
            for t in transfer(seed)[1]:
                w.writerow([seed, t.key, t.prompt, t.target, t.foil, t.mate, t.expected_row])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--main", nargs=4, type=Path)
    study = cli.add_mutually_exclusive_group(required=True)
    study.add_argument("--echo", nargs=4, type=Path)
    study.add_argument("--transfer", nargs=4, type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if bool(args.main) != bool(args.echo):
        cli.error("--main and --echo must be supplied together")
    reports, joined = [], []
    for i, path in enumerate(args.echo or args.transfer):
        seed = (SEEDS if args.echo else tuple(COHORTS))[i]
        raw = parse(path.read_text(encoding="utf-8"))
        main = parse(args.main[i].read_text(encoding="utf-8")) if args.echo else None
        reports.append(audit(raw, seed, main))
        joined.extend(dict(r, phase=f"small-{seed}") for r in raw)
    report = combine(reports, "echo" if args.echo else "transfer")
    if args.out:
        ledger(joined, args.out)
        if args.transfer:
            transfer_prompts(args.out.with_name("transfer-prompts.csv"))
    print(json.dumps(report, indent=2, allow_nan=False))
