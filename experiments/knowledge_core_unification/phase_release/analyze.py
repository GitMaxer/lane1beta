"""Rebuild all descriptive results from the six immutable native logs."""
from __future__ import annotations

import csv
import io
import json
from collections import Counter
from itertools import product

import inventory
from verify import EOS, ROOT, check, decode, load, verify


def cohort(k):
    if k.startswith(("AB", "BA")):
        return "double"
    if k.startswith(("A", "B")):
        return "single"
    return k.split(".")[0]


def metrics(r):
    goal = r["expected"]
    if goal is None:
        return {}
    ids = r["ids"]
    n = len(goal)-1
    words = [x for x in ids if x != EOS]
    prefix = words[:n] == goal[:-1]
    stopped = r["finish"] == "learned_eos"
    return dict(exact=stopped and ids == goal, prefix=prefix, early=stopped and len(words) < n,
                correct_stop=stopped and len(words) == n, extra=len(words) > n,
                extra_repeat=bool(n and prefix and len(words) > n and words[n] == words[n-1]),
                no_event=r["finish"] == "no_mesh_event", budget=r["finish"] == "token_budget")


def exact(r):
    return metrics(r).get("exact", False)


def matched_pairs(block):
    ok = []
    for i, w in product(range(4), (2, 3)):
        keys = [f"{order}{i}.{w}" for order in ("AB", "BA")]
        if all(k in block and exact(block[k]) for k in keys):
            ok.append(f"{i}.{w}")
    return ok


def summarize(block):
    scores = [metrics(r) for r in block.values() if r["expected"] is not None]
    counts = {k: sum(s[k] for s in scores) for k in scores[0]} if scores else {}
    cohorts = {kind: sum(exact(r) for k, r in block.items() if cohort(k) == kind)
               for kind in ("single", "double", "self", "equal", "silence")}
    return dict(total=len(scores), **counts, **cohorts, paired=len(matched_pairs(block)))


def compare(live, baseline):
    common = [k for k in live if k in baseline]
    won = [k for k in common if exact(live[k]) and not exact(baseline[k])]
    lost = [k for k in common if not exact(live[k]) and exact(baseline[k])]
    return dict(won=won, lost=lost, protected_loss=[k for k in lost if cohort(k) != "double"],
                changed=[k for k in common if live[k]["ids"] != baseline[k]["ids"]])


def decision(per_seed):
    gains, failures = 0, []
    for seed, result in per_seed.items():
        scores = result["arms"]
        better = True
        for arm in ("stock", "sham"):
            diff = scores["live"]["paired"]-scores[arm]["paired"]
            if diff <= 0:
                better = False
            if diff < 0:
                failures.append([seed, arm, "paired", diff])
            if scores["live"]["early"] > scores[arm]["early"]:
                failures.append([seed, arm, "early", scores["live"]["early"]-scores[arm]["early"]])
            lost = result["vs"][arm]["protected_loss"]
            if lost:
                failures.append([seed, arm, "lost", lost])
        gains += int(better)
    if gains < 2:
        failures.append(["joint_strict_gains", gains])
    return dict(passed=not failures, strict_gains=gains, failures=failures)


def difference(a, b, keys):
    for i, (x, y) in enumerate(zip(a, b)):
        if any(x.get(k) != y.get(k) for k in keys):
            return i
    return min(len(a), len(b)) if len(a) != len(b) else None


def concordance(a, b):
    x, y = a["paths"], b["paths"]
    physical = ("frames", "recovery", "feature", "event", "winner", "eos", "eos_rank")
    n = len(a["expected"])-1
    return dict(first_input=difference(x, y, ("delivered", "scale")),
                first_codec=difference(x, y, ("encoded",)),
                first_physical=difference(x, y, physical),
                first_choice=difference(x, y, ("winner",)),
                full_prefix=(len(x) >= n and len(y) >= n and
                             all(p["event"] for p in x[:n]+y[:n]) and
                             difference(x[:n], y[:n], physical) is None),
                correct_prefix=metrics(a)["prefix"] and metrics(b)["prefix"],
                same_ids=a["ids"] == b["ids"], same_receipt=a["receipt"] == b["receipt"])


def training(waves):
    records = [p for r in waves for p in r["records"]]
    result = dict(steps=len(records), events=sum(r["writes"] for r in waves),
                  positive_delta=sum(p["delta"] > 0 for p in records),
                  dendritic=sum(r["dendritic"] for r in waves), ticks=sum(r["ticks"] for r in waves),
                  skips=dict(Counter(p["skip"] for p in records if not p["event"])),
                  traces=dict(Counter(t["status"] for r in waves for t in r["traces"])))
    for n, r in enumerate(waves, 1):
        for kind, stop in (("eos", True), ("word", False)):
            ps = [p for p in r["records"] if (p["target"] == EOS) == stop]
            actual = [p["pre"]["winner"] for p in ps if p["event"]]
            result[f"{n}.{kind}"] = dict(eligible=len(ps), event=len(actual), eos=actual.count(EOS),
                                         correct=sum(p["event"] and p["pre"]["winner"] == p["target"]
                                                     for p in ps))
    return result


def csv_text(records):
    out = io.StringIO()
    writer = csv.DictWriter(out, list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return out.getvalue()


def trajectory_stats(block):
    data = [(i, len(r["expected"])-1, p) for r in block.values()
            for i, p in enumerate(r["paths"])]
    result = {}
    for kind, paths in (("word", [p for i, n, p in data if i < n]),
                        ("terminal", [p for i, n, p in data if i == n]),
                        ("extra", [p for i, n, p in data if i > n])):
        if not paths:
            continue
        result[kind] = dict(n=len(paths), events=sum(p["event"] for p in paths),
                            eos=sum(p["winner"] == EOS for p in paths),
                            low=sum(p["gain"] < .5 for p in paths),
                            min_gain=min(p["gain"] for p in paths), max_gain=max(p["gain"] for p in paths),
                            min_mass=min(p["mass"] for p in paths), max_mass=max(p["mass"] for p in paths))
    return result


def rebuild():
    inventory.validate()
    manifest = decode((ROOT/"runs.json").read_bytes())
    all_names = {f"{s}-{m}" for s, m in product(inventory.SOURCE, inventory.MODES)}
    check(len(manifest) == len(all_names) and {m["name"] for m in manifest} == all_names
          and len({m["job_id"] for m in manifest}) == len(manifest), "incomplete jobs")
    by_name = {m["name"]: m for m in manifest}
    result = {}
    answers, contrasts, arms, signals, training_rows = [], [], [], [], []
    for seed in inventory.SOURCE:
        owners, heads = {}, []
        detail = result[seed] = {}
        for mode in inventory.MODES:
            meta = by_name[f"{seed}-{mode}"]
            rows = load(meta)
            blocks, waves = verify(rows, meta)
            heads.append(rows[1])
            owners[mode] = blocks
            train = detail[mode+"_training"] = training(waves)
            for i in range(1, 25):
                for kind in ("word", "eos"):
                    training_rows.append(dict(seed=seed, mode=mode, wave=i, target=kind,
                                              **train[f"{i}.{kind}"]))
            for name, block in blocks.items():
                if name not in ("denied", "fallback"):
                    arms.append(dict(seed=seed, mode=mode, block=name, **summarize(block)))
                for k, r in block.items():
                    tag = dict(seed=seed, mode=mode, block=name, key=k)
                    answers.append(dict(**tag, prompt=r["prompt"], expected=r["expected"], actual=r["ids"],
                                        output=r["output"], finish=r["finish"], exact=metrics(r).get("exact"),
                                        ticks=r["ticks"], receipt=r["receipt"]))
                    for p in r["paths"]:
                        signals.append(dict(**tag, **{f: p.get(f) for f in (
                            "pos", "prefix", "event", "winner", "eos", "eos_rank", "peak", "mass", "gain",
                            "share", "credit", "hold_live", "hold_actual", "raw_actual", "scale",
                            "norm_error", "frames", "recovery", "feature", "delivered", "encoded")}))
            ref = blocks["live" if mode == "field" else "release"]
            for name, block in blocks.items():
                if name in ("denied", "fallback", "mid") or block is ref:
                    continue
                for k, r in block.items():
                    contrasts.append(dict(seed=seed, mode=mode, block=name, key=k,
                                          **concordance(ref[k], r), reference=ref[k]["ids"], actual=r["ids"]))
            detail[mode+"_retention"] = compare({k: ref[k] for k in blocks["mid"]}, blocks["mid"])
        # Legacy is a descriptive benchmark with a different intervention and teacher.
        # All comparisons in the gate use the same restored field owner.
        check(all(heads[0][k] == heads[1][k] for k in ("labels", "axes")), "seed or axes mismatch")
        detail["initial_owners"] = {m: h["owner"] for m, h in zip(inventory.MODES, heads, strict=True)}
        detail["identical_init"] = heads[0] == heads[1]
        f, legacy = owners["field"], owners["legacy"]
        live = f["live"]
        detail["arms"] = {name: summarize(block) for name, block in f.items()}
        detail["legacy"] = {name: summarize(block) for name, block in legacy.items()}
        detail["vs"] = {name: compare(live, f[name]) for name in inventory.ARMS if name != "live"}
        detail["vs"]["legacy"] = compare(live, legacy["release"])
        detail["pairs"] = {name: matched_pairs(f[name]) for name in inventory.ARMS}
        detail["dynamics"] = trajectory_stats(live)
        detail["denied"] = {k: dict(ids=r["ids"], raw=f["fallback"][k]["ids"],
                                     same_receipt=r["receipt"] == f["fallback"][k]["receipt"])
                            for k, r in f["denied"].items()}
        detail["revoke"] = {k: dict(before=live[k]["ids"], after=r["ids"], exact=exact(r))
                            for k, r in f["revoke"].items()}
    report = dict(gate=decision(result), seeds=result)
    return {"results.json": json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n",
            "responses.csv": csv_text(answers), "comparisons.csv": csv_text(contrasts),
            "scores.csv": csv_text(arms), "training.csv": csv_text(training_rows),
            "decisions.csv.gz": csv_text(signals)}


if __name__ == "__main__":
    import argparse
    import gzip

    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--check", action="store_true")
    options = args.parse_args()
    for name, text in rebuild().items():
        target = ROOT/name
        if options.check:
            data = target.read_bytes()
            if name.endswith(".gz"):
                data = gzip.decompress(data)
            check(data == text.encode(), "stale table "+name)
        else:
            data = text.encode()
            target.write_bytes(gzip.compress(data, mtime=0) if name.endswith(".gz") else data)
    print(json.loads((ROOT/"results.json").read_bytes())["gate"])
