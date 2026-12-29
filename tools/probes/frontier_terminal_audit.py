"""Audit the 03.3.5 terminal teaching ablation against the original episode jobs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from tools.probes.frontier_binding_audit import (
    EOS, audit_bounds, controls, ep, episodic, keyed, one, parse, require, terminal)
from tools.probes.frontier_factor_tables import num, table
from tools.probes.frontier_initiation_tables import ledger

TESTS = [t for b, _, ts in terminal.blocks() if b == "bound" for t in ts]


def outcomes(group, labels):
    c = controls(group, group)
    doubles = [(group[t.key], [labels[w] for w in t.answer]) for t in TESTS if t.task == "two"]
    return dict(c, first=sum(r["ids"][:1] == ids[:1] for r, ids in doubles),
                prefix=sum(r["ids"][:2] == ids for r, ids in doubles),
                early=sum(r["ids"] == [ids[0], EOS] for r, ids in doubles),
                immediate=sum(r["ids"] == [EOS] for r, _ in doubles))


def matched_steps(group):
    """Same first ID, different instructions. Compare the next delivered query and physical read."""
    steps = {}
    for t in TESTS:
        if t.task != "two":
            continue
        one_word, two_words = group[t.key[4:]], group[t.key]
        if (one_word["exact"] and two_words["ids"][:1] == one_word["ids"][:1]
                and len(two_words["steps"]) >= 2 and two_words["steps"][1]["event"]):
            steps[t.key] = {k: [r["steps"][1][k] for r in (one_word, two_words)]
                            for k in ("query", "feature", "eos", "winner")}
    return steps


def paired(original, rerun):
    ref, before = audit_bounds(original)
    job, after = audit_bounds(rerun)
    require((ref["study"], job["study"]) == ("episode", "terminal") and
            ref["seed"] == job["seed"] and ref["labels"] == job["labels"], "unmatched jobs")
    episodic(original, ref, before)
    snap = one(rerun, "snapshot")
    require(snap == ref["snapshot"] and snap["restored"] is True, "snapshot mismatch")
    phases = keyed([r for r in rerun if r["stage"] == "phase"], range(1, 11), "wave")
    for train in job["training"]:
        phase = phases[train["wave"]]
        miss = phase["missing"]
        require(phase["delivered"] == train["events"] and len(miss) == 3 and
                all(type(m) is int and 0 <= m <= n for m, n in zip(miss, train["events"]))
                and sum(miss) == train["eventless"], "invalid phase totals")
    old, new = before["bound"], after["bound"]
    lost, margins = [], {}
    for t in TESTS:
        a, b = old[t.key], new[t.key]
        z = b["route"]
        require(z == a["route"] and z["status"] == "addressed" and z["row"] == t.row
                and z["source"] == int(t.source) and z["target"] == int(t.key[-1])
                and a["upstream"] == b["upstream"], "changed episode read")
        require(all(p["query"] == q["query"] for p, q in zip(a["steps"], b["steps"])),
                "changed free query")
        if t.task != "two":
            if a["exact"] and not b["exact"]:
                lost.append(t.key)
        elif all(len(r["steps"]) >= 2 and r["steps"][1]["event"]
                 and r["ids"][0] == job["labels"][t.answer[0]] for r in (a, b)):
            margins[t.key] = [r["steps"][1]["eos"] for r in (a, b)]
    job.update(snapshot=snap, phases=list(phases.values()), reference=ref["source"],
               reference_owner=ref["owner"], baseline=outcomes(old, job["labels"]),
               bound=outcomes(new, job["labels"]), stock=outcomes(after["stock"], job["labels"]),
               lost=lost, second_margins=margins,
               matched_steps=dict(baseline=matched_steps(old), bound=matched_steps(new)),
               missing=[sum(p["missing"][i] for p in phases.values()) for i in range(3)],
               echo={b: [sum(r["exact"] for k, r in after[b].items() if k.endswith(s))
                         for s in ("one", "two")] for b in ("before", "raw")})
    return job


def benefit(jobs):
    keyed(jobs, ep.SEEDS, "seed")
    require(all(j[k] == jobs[0][k] for j in jobs for k in ("labels", "source", "reference")),
            "mixed source or vocabulary")
    changes = [j["bound"]["two"]-j["baseline"]["two"] for j in jobs]
    return not any(j["lost"] for j in jobs) and min(changes) >= 0 and sum(d > 0 for d in changes) >= 2


def stats(pairs):
    def med(x):
        return num(median(x)) if pairs else "—"
    diffs = [b-a for a, b in pairs]
    return [len(pairs), med([a for a, b in pairs]), med([b for a, b in pairs]),
            med(diffs), sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)]


def report(jobs, passed):
    out = ["# Frontier 03.3.5 · Terminal teaching", "",
           "[Design](TERMINAL.md) · [Receipts](terminal.json) · [Original episode](MEASUREMENTS.md)", "",
           "The benefit criterion " + ("passed." if passed else "was unmet."), "",
           "Each instance has 18 matched sets. First and Prefix count the first one and two correct "
           "IDs of a double request, ignoring termination. Early means correct first word then EOS. "
           "Double requires both words then EOS. Complete requires all three responses exact.", ""]
    rows = []
    for j in jobs:
        for arm in ("baseline", "bound", "stock"):
            r = j[arm]
            s = j["seed"]
            file = "decisions" if arm == "baseline" else "terminal"
            rows.append([f"[{s}]({file}-{s}.csv)", arm]+[r[k] for k in (
                "ordinary", "silent", "first", "immediate", "early", "prefix", "two", "triples")])
    table(out, ["Seed", "Arm", "Ordinary", "Silence", "First", "Immediate EOS", "Early", "Prefix",
                "Double", "Complete"], rows)
    out.extend(["Baseline is the original bound arm. Bound and stock use retrained instances. "
                "The next table pairs second decisions only if both emitted the expected first word "
                "and both had a second event. Positive margins favor EOS. Delta is the median paired "
                "change. Up and Down count strict changes. Repeated cues are dependent.", ""])
    sets = [list(j["second_margins"].values()) for j in jobs]
    table(out, ["Seed", "N", "Old median", "New median", "Delta", "Up", "Down"],
          [[j["seed"], *stats(p)] for j, p in zip(jobs, sets)]+[["All", *stats(sum(sets, []))]])
    out.extend(["Within each instance, compare the ordinary and double requests after the same correct "
                "first ID and an exact ordinary response. Both must have a second event. The four "
                "counts show unequal second-step hashes, margins and decisions. A changed hash "
                "only indicates a difference somewhere in the array.", ""])
    fields = ("query", "feature", "eos", "winner")
    table(out, ["Seed", "Arm", "N", "Query", "Feature", "EOS margin", "Winner"],
          [[j["seed"], arm, len(m), *[sum(v[k][0] != v[k][1] for v in m.values()) for k in fields]]
           for j in jobs for arm, m in j["matched_steps"].items()])
    out.extend(["Loss counts original ordinary or silent successes lost. Missing counts teaching calls "
                "without a Mesh winner by position out of 180, 180 and 90. Echo lists exact single and "
                "double imitation out of nine each. Last three columns cover all 162 recorded responses "
                "in the retrained instance, including rechecks.", ""])
    table(out, ["Seed", "Loss", "Missing 1", "Missing 2", "Missing 3", "Raw echo", "Assisted echo",
                "Learned EOS", "No event", "Budget"],
          [[j["seed"], len(j["lost"]), *j["missing"], *[" / ".join(map(str, j["echo"][b]))
            for b in ("raw", "before")], *[j["finishes"].get(k, 0) for k in (
                "learned_eos", "no_mesh_event", "token_budget")]] for j in jobs])
    return "\n".join(out)


def write(root, logs):
    records = {}
    for raw in logs:
        start = one(raw, "start")
        key = start["study"], start["seed"]
        require(key not in records, "duplicate job")
        records[key] = raw
    require(set(records) == {(m, s) for m in ("episode", "terminal") for s in ep.SEEDS},
            "incomplete terminal panel")
    jobs = [paired(records["episode", s], records["terminal", s]) for s in ep.SEEDS]
    passed = benefit(jobs)
    root.mkdir(exist_ok=True, parents=True)
    stimuli = [t for _, _, ts in terminal.blocks() for t in ts]
    for j in jobs:
        s = j["seed"]
        ledger(root/f"terminal-{s}.csv", records["terminal", s], j, stimuli=stimuli)
    data = dict(benefit=passed, jobs=jobs, installation=False)
    (root/"terminal.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    (root/"TERMINAL_RESULTS.md").write_text(report(jobs, passed), encoding="utf-8")
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("logs", nargs=6, type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    write(args.out, [parse(p.read_text(encoding="utf-8")) for p in args.logs])
