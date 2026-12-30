"""Lossless native receipts and measured tables for Frontier 03.3.6."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from tools.probes.frontier_continuation_audit import (
    COMPARISONS, PHASES, PROBES, audit, decisions, one, outcome, parse,
    phase, require, study, target_ids, training_metrics, transfer)
from tools.probes.frontier_factor_tables import table

TEXT = {"stage", "key", "task", "prompt", "block", "arm", "finish", "output", "receipt", "upstream"}
COLUMNS = ("stage", "block", "key", "task", "arm", "prompt", "ids", "output", "exact", "finish",
           "wave", "index", "pos", "target", "event", "winners", "pre", "gain", "factor", "delta",
           "credit_ticks", "extra", "before", "after", "encoded", "focused", "skip", "delivered",
           "ticks", "rank", "margin", "target_eos", "ca3", "route", "steps", "path", "receipt")


def dump(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False, sort_keys=True)


def save_ledger(root, raw, job):
    """Use plain text for human-readable fields and JSON for typed values, including null."""
    for name in ("speech", "learning"):
        subset = [(i, r) for i, r in enumerate(raw) if (r["stage"] == "response") == (name == "speech")]
        keys = set().union(*(row.keys() for _, row in subset))
        cols = [k for k in COLUMNS if k in keys]+sorted(keys-set(COLUMNS))
        summary = ["expected", "outcome"] if name == "speech" else ["phase"]
        with (root/f"{job['tag']}-{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["record", *summary, *cols])
            for i, r in subset:
                if name == "speech":
                    t = PROBES[r["key"]]
                    if job["replication"]:
                        t = transfer.convert(t)
                    result = [dump(target_ids(t, job["labels"]) or None),
                              outcome(r, job["labels"]) if t.task == "two" else ""]
                else:
                    result = [phase(r) if r["stage"] == "credit" else ""]
                writer.writerow([i, *result, *["" if k not in r else r[k] if k in TEXT else dump(r[k])
                                              for k in cols]])


def load_ledger(root, tag):
    items, summary = {}, {}
    for name in ("learning", "speech"):
        with (root/f"{tag}-{name}.csv").open(newline="", encoding="utf-8") as f:
            for d in csv.DictReader(f):
                idx = int(d.pop("record"))
                require(idx not in items, "duplicate record")
                stage = d["stage"]
                require((stage == "response") == (name == "speech"), "wrong ledger")
                summary[idx] = [d.pop(k) for k in (("expected", "outcome") if name == "speech" else ("phase",))]
                items[idx] = {k: v if k in TEXT else json.loads(v) for k, v in d.items()
                              if v != "" or (k == "output" and stage == "response")}
    require(set(items) == set(range(len(items))), "missing ledger row")
    raw = [items[i] for i in range(len(items))]
    s = one(raw, "start")
    require(tag == f"{s['seed']}-{s['condition']}", "ledger identity")
    labels = one(raw, "labels")["mapping"]
    for i, r in enumerate(raw):
        if r["stage"] == "response":
            t = PROBES[r["key"]]
            if s["seed"] in transfer.SEEDS:
                t = transfer.convert(t)
            derived = [dump(target_ids(t, labels) or None), outcome(r, labels) if t.task == "two" else ""]
        else:
            derived = [phase(r) if r["stage"] == "credit" else ""]
        require(derived == summary[i], "ledger annotations")
    return raw


def number(v):
    return "—" if v is None else f"{v:.4f}"


def panel(out, jobs, records, result, replication):
    title = "Independent words" if replication else "Primary words"
    modes = transfer.CONDITIONS if replication else study.CONDITIONS
    by_mode = {m: [j for j in jobs if j["condition"] == m] for m in modes}
    out.extend([f"## {title}", "", "Each condition includes 54 matched sets across three instances. "
                "All exact responses require an observed EOS. Stock has no access to the supplied facts. "
                "Joint requires both the ordinary word and silence. Complete also requires the double.", ""])
    rows = []
    for mode, group in by_mode.items():
        for arm in ("stock", "bound"):
            a = [j["answers"][arm] for j in group]
            b = [j["doubles"][arm] for j in group]
            rows.append([mode, arm, *[sum(len(r[k]) for r in a) for k in ("ordinary", "silent", "joint")],
                         *[sum(r[k] for r in b) for k in ("first", "visits", "prefix", "exact")],
                         sum(len(r["triples"]) for r in a), sum(r["safe"] for r in a)])
    table(out, ["Condition", "Arm", "Ordinary", "Silence", "Joint", "First", "Second event",
                "Prefix", "Double", "Complete", "Fallback /12"], rows)
    out.extend(["The next rows show exact doubles on the same prompts. The last three columns count "
                "complete triples by source role. Each role has 18 opportunities per condition.", ""])
    table(out, ["Condition", "Bound", "Quiet", "Roll", "Hold", "Person", "Color", "Object"],
          [[mode, *[sum(j["doubles"][a]["exact"] for j in group) for a in study.ARMS[1:]],
            *[sum(j["answers"]["bound"]["by_source"][i] for j in group) for i in range(3)]]
           for mode, group in by_mode.items()])
    out.extend(["### Decision checks", "",
                "Paired margin compares the second target against EOS on the intersection with a "
                "correct first ID and a second event in both conditions. Show the median paired change. "
                "Lost ordinary and silent items are counted separately, without cancelling gains.", ""])
    rows = []
    for mode, base in COMPARISONS:
        if mode not in result["comparisons"]:
            continue
        c = result["comparisons"][mode]
        reasons = [k for k, v in c["checks"].items() if not v]
        for p in c["pairs"]:
            rows.append([mode, base, p["seed"], p["delta"], len(p["gained"]), len(p["lost"]),
                         len(p["lost_ordinary"]), len(p["lost_silence"]), p["n"], number(p["paired_margin"]),
                         p["improved"], ", ".join(reasons) or "passed"])
    table(out, ["Change", "Base", "Seed", "Net", "Gains", "Losses", "Lost ordinary", "Lost silence",
                "Matched", "Margin change", "Up", "Unmet across seeds"], rows)
    if not replication:
        table(out, ["Seed", "Credit", "Credit with focus", "Focus", "Focus with credit", "Interaction"],
              [[s, *[v[k] for k in ("credit", "credit_given_focus", "focus", "focus_given_credit", "interaction")]]
               for s, v in result["contrasts"].items()])
    out.extend(["### Teaching", "",
                "First is the first word of either response. Stop and continue are both at position two. "
                "Terminal is EOS after two words. Rank and margin against the best other token use "
                "only eventful calls. Missing counts calls with no Mesh winner. Delta sums the norms "
                "of actual projector writes. Extra and recovered refer to training windows.", ""])
    rows, geom, learning = [], [], []
    for mode, group in by_mode.items():
        all_calls = [r for j in group for r in records[j["tag"]] if r["stage"] == "credit"]
        for k in PHASES:
            calls = [r for r in all_calls if phase(r) == k]
            m = training_metrics(calls)
            rows.append([mode, k, *[m[a] for a in ("n", "missing", "updated", "correct", "eos")],
                         number(m["rank"]), number(m["margin"]), m["ticks"], number(m["delta"]),
                         m["extra"], m["recovered"]])
            if k not in ("stop", "continue"):
                continue
            geom.append([mode, k, *[number(m[a]) for a in ("before", "after", "encoded", "gain")]])
            for start in (1, 6):
                window = [r for r in calls if start <= r["wave"] < start+5]
                stats = training_metrics(window)
                learning.append([mode, k, f"{start}–{start+4}", stats["updated"], stats["correct"],
                                 stats["eos"], number(stats["rank"]), number(stats["margin"])])
    table(out, ["Mode", "Phase", "N", "Missing", "Updates", "Correct", "EOS", "Rank", "Margin",
                "Credit ticks", "Delta", "Extra", "Recovered"], rows)
    out.extend(["Median cosine with the current query before rotation, after rotation and after temporal "
                "encoding. Gain sums the effective learning rates of applied writes.", ""])
    table(out, ["Mode", "Phase", "Before", "After", "Encoded", "Gain"], geom)
    out.extend(["Each five-wave interval includes 135 scheduled requests per target type. "
                "Teacher ranks are measured before the corresponding write.", ""])
    table(out, ["Mode", "Phase", "Waves", "Updates", "Correct", "EOS", "Rank", "Margin"], learning)
    out.extend(["### Individual instances", "",
                "Each bound row partitions 18 double requests. First miss combines missing or wrong first "
                "words. End miss combines missing EOS and an extra word after a correct prefix. "
                "Rank and advantage are medians on second events with a correct first ID. Runner-up "
                "counts intended words ranked second after EOS.", ""])
    rows, totals = [], []
    for j in jobs:
        tag = j["tag"]
        d = j["doubles"]["bound"]
        c = Counter(d["statuses"])
        rows.append([f"[{tag}](receipts/{tag}-speech.csv)", c["immediate"],
                     c["wrong_first"]+c["missing_first"], c["missing_second"], c["early"], c["wrong_second"],
                     c["extra_word"]+c["missing_end"], d["exact"], d["visits"], d["runner_up"],
                     number(d["rank"]), number(d["advantage"])])
        totals.append([f"[{tag}](receipts/{tag}-learning.csv)", *j["echo"]["raw"], *j["echo"]["before"],
                       *[j["finishes"].get(a, 0) for a in ("learned_eos", "no_mesh_event", "token_budget")],
                       j["recovery"], sum(w["ticks"] for w in j["training"])])
    table(out, ["Speech", "Immediate", "First miss", "No second", "Early EOS", "Wrong second",
                "End miss", "Exact", "Events", "Runner-up", "Rank", "Advantage"], rows)
    out.extend(["Echo counts are out of nine per column. Finish counts include all 224 free responses "
                "per instance. Extra windows are counted on free speech only.", ""])
    table(out, ["Learning", "Raw one", "Raw two", "Echo one", "Echo two", "Learned EOS",
                "Missing event", "Budget", "Extra windows", "Train ticks"], totals)


def compile_report(root, logs):
    folder = root/"receipts"
    folder.mkdir(exist_ok=True, parents=True)
    records, result = {}, {}
    out = ["# Frontier 03.3.6 · Native measurements", "",
           "[Primary](README.md) · [Replication](TRANSFER.md) · [Machine-readable results](audit.json)", ""]
    for replication, panel_spec in ((False, study), (True, transfer)):
        jobs = []
        for raw in logs:
            if one(raw, "start")["seed"] not in panel_spec.SEEDS:
                continue
            job = audit(raw, replication)
            require(job["tag"] not in records, "duplicate job")
            records[job["tag"]] = raw
            jobs.append(job)
        decision = decisions(jobs, replication)
        jobs.sort(key=lambda j: (panel_spec.CONDITIONS.index(j["condition"]), j["seed"]))
        for j in jobs:
            tag = j["tag"]
            save_ledger(folder, records[tag], j)
            require(load_ledger(folder, tag) == records[tag], "lossy receipt export")
        result["replication" if replication else "primary"] = dict(decision=decision, jobs=jobs)
        panel(out, jobs, records, decision, replication)
    require(len(logs) == len(records), "unknown jobs")
    (root/"MEASUREMENTS.md").write_text("\n".join(out), encoding="utf-8")
    (root/"audit.json").write_text(json.dumps(result, indent=2, allow_nan=False, sort_keys=True)+"\n",
                                   encoding="utf-8")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--logs", type=Path, nargs=21)
    source.add_argument("--receipts", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.logs:
        raw = [parse(p.read_text(encoding="utf-8")) for p in args.logs]
    else:
        raw = [load_ledger(args.receipts, p.name.removesuffix("-speech.csv"))
               for p in sorted(args.receipts.glob("*-speech.csv"))]
    compile_report(args.out, raw)
