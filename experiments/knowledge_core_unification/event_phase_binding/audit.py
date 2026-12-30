"""Recompute the 0339 gates from the full registered panels. No model or tokenizer required."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "ordered_recall"))
import cohort
from prompts import parse

EOS = 50256
CODES = dict(zip(cohort.WORDS, [3619, 8049, 3409, 16693], strict=True))
CODES.update(dict(zip(cohort.vocabulary(4721), [6233, 9121, 7967, 3561], strict=True)))
MODES = ("bound", "unbound")
FOLLOWUP_SHA = "81a75704b92101a4cffd2ad1141c08f93c0d1614"
CONFIRM_SHA = "3391571b00530ea9979df1e0fdd152f26f8ee995"
CONFIRM_PINS = {
    "binding.py": "5b1518acb9e09af64e87c3b9bcb60338cbc347fb7f55c55fdd24ed4b6f98c405",
    "launch.py": "c3af4f21def2b4c7951b57c2e56225991b401ddbf3b6c173e487c33b57af79bf",
    "cohort.py": "c36d90435117a044b10663c1b3e7518e7bb29220b287f34c783f8380a8afa033",
}
FOLLOWUP_PINS = {
    "binding.py": CONFIRM_PINS["binding.py"],
    "cohort.py": "95fef07458c805fd024830c3b967f05b3c5b0c59da652bfafafe0e33831984fb",
    "launch.py": "7d81e500121758b8804705ec2a3a4c6041f6cc3185543c848161173228e81402",
    "owner.py": "5f864453853a1be30b16afbb83a6aa48222984ceb7c03e47664969865b14fd66",
}
LEGACY = "45cd5ca48a38e3d6566eda4eeed35d5935828112"
LEGACY_PINS = {'owner.py': FOLLOWUP_PINS['owner.py'],
               'binding.py': 'a3dd1f7f605b699caea813fec803de0dae96855175f5308c57d7119f87d3906a',
               'cohort.py': 'c05d73cc658dd3af20fe0acadd9935aa1c4bf56b93875d1b618f4ae77b0aa0d2',
               'launch.py': 'bcbb5c4994fda40c8e61b1a7dc8f78a1654901a3a56d41c1600786f6ca672796'}


def check(ok, what):
    if not ok:
        raise ValueError(what)


def exact(row):
    return row["finish"] == "learned_eos" and row["ids"] == row["expected"]


def path_check(path, pos, prefix):
    windows = path["windows"]
    check(path["pos"] == pos and path["prefix"] == prefix, "prefix")
    check(1 <= len(windows) <= 2 and not any(w["event"] for w in windows[:-1]), "surplus retry")
    ticks = [t for w in windows for t in w["ticks"]]
    check(ticks and ticks == list(range(ticks[0], ticks[-1]+1)), "window clocks")
    for w in windows:
        check(len(w["ticks"]) == len(w["mesh"]) > 0 and w["event"] is (w["winners"] > 0)
              and (not w["event"] or w["spikes"] > 0), "physical event")
    check(path["event"] is windows[-1]["event"]
          and (path["scores"] is not None) == path["event"], "availability")
    if not path["broken"]:
        check(path["encoded"] == windows[0]["drive"], "wrong initial drive")
    if path["mask"] is None:
        check(path["read"] == path["physical"], "changed unbound features")
    return ticks


def verified_slot(prompt, source, status):
    clause, = parse(prompt)
    check(tuple(source["slot"]) == clause.key and source["status"] == status
          and source["span"] == [clause.start, clause.end], "wrong source occurrence")


def active(mode, position):
    return mode in ("onset", "shared", "contrast") or (mode in ("bound", "phase") and position > 0)


def verify_answer(row, trial):
    expected = [CODES[w] for w in trial.answer] + [EOS]
    check(row["prompt"] == trial.prompt and row["expected"] == expected, "inventory")
    if trial.answer:
        source, = row["sources"]
        verified_slot(trial.prompt, source, "QUALIFIED")
        check(source.get("trace") == "unique" and source["resonance"] >= .99999
              and source["row"] >= 0, "source witness")
    else:
        check(all(p["mask"] is None for p in row["paths"]), "unauthorized key")
        if trial.key == "silence":
            check(not row["sources"], "silence borrowed a role")
        else:
            source, = row["sources"]
            verified_slot(trial.prompt, source, "CONFLICT" if trial.key == "conflict" else "UNKNOWN")
            check("direction" not in source, "unqualified direction")
    check(1 <= len(row["paths"]) <= 3, "decision count")
    ids, ticks = [], []
    finish = None
    for i, p in enumerate(row["paths"]):
        check(finish is None and p["phase"] == i and not p["broken"], "after terminal")
        frames = path_check(p, i, ids)
        check(not ticks or frames[0] == ticks[-1]+1, "inter-decision clock")
        ticks.extend(frames)
        winner = p["winner"]
        if p["event"]:
            check(type(winner) is int and 0 <= winner <= EOS and math.isfinite(p["eos_margin"]),
                  "decision winner")
            check((winner == EOS) == (p["eos_margin"] > 0.), "EOS margin")
            ids.append(winner)
            if winner == EOS:
                finish = "learned_eos"
        else:
            check(winner is None and p["eos_margin"] is None, "silent score")
            finish = "no_mesh_event"
    if finish is None:
        check(len(ids) == 3, "short budget")
        finish = "token_budget"
    check(row["ids"] == ids and row["finish"] == finish and row["ticks"] >= len(ticks),
          "committed decisions")
    if all(i in CODES.values() or i == EOS for i in ids):
        words = {v: k for k, v in CODES.items()}
        check(row["output"] == " ".join(words[i] for i in ids if i != EOS), "surface text")


def teacher(wave, seed, flip, mode):
    tasks = cohort.lessons(seed, wave["wave"], flip)
    check(wave["tasks"] == [t.key for t in tasks] and len(wave["traces"]) == 4, "lesson order")
    rows = iter(wave["records"])
    for j, t in enumerate(tasks):
        source, = wave["sources"][j]
        verified_slot(t.prompt, source, "QUALIFIED")
        check(source["source"] == source["direction"], "foreign teaching direction")
        broken = False
        phase = 0
        goal = [CODES[w] for w in t.answer]+[EOS]
        for pos, target in enumerate(goal):
            p = next(rows)
            check(p["task"] == j and p["target"] == target and p["broken"] is broken, "teacher")
            path_check(p, pos, goal[:pos])
            check(p["phase"] == phase and (p["mask"] is not None) == (active(mode, pos) and not broken),
                  "teacher source phase")
            if p["event"] and not broken:
                phase += 1
            if p["event"]:
                check(p["pre"] is not None and p["credit_calls"] == 2 and p["skip"] is None
                      and p["delta"] >= 0 and p["ticks"] > 0, "event credit")
            else:
                check(p["pre"] is None and p["credit_calls"] == 0 and p["delta"] == p["ticks"] == 0
                      and p["skip"] == "no_mesh_winner_event", "silent credit")
                broken = True
    check(next(rows, None) is None and sum(p["event"] for p in wave["records"]) == wave["writes"],
          "write count")


def read_log(path, seed, mode):
    data = path.read_bytes()
    if data.startswith(b"\x1f\x8b"):
        data = gzip.decompress(data)
    rows = iter(json.loads(line[6:]) for line in data.splitlines() if line.startswith(b"EP339 "))
    setup = next(rows)
    check((setup["stage"], setup["seed"], setup["mode"], setup["vocab"], setup["shape"])
          == ("setup", seed, mode, 50257, [4, 256]), "setup")
    for name in ("owner.py", "binding.py", "launch.py", "cohort.py", "experiment339.py"):
        expected = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        if setup["source"]["source_checkout_sha"] == LEGACY:
            expected = LEGACY_PINS.get(name, expected)
        elif setup["source"]["source_checkout_sha"] == FOLLOWUP_SHA:
            expected = FOLLOWUP_PINS.get(name, expected)
        elif setup["source"]["source_checkout_sha"] == CONFIRM_SHA:
            expected = CONFIRM_PINS.get(name, expected)
        check(setup["scripts"][name] == expected,
              "changed implementation "+name)
    check(setup["assets"] == {
        "vocab.json": "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
        "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"},
        "public vocabulary changed")
    check(setup["source"]["source_checkout_tracked_dirty"] is False
          and setup["source"]["runtime_source_sha256"] ==
          "87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71",
          "dirty or foreign runtime")
    owners = []
    for flip in range(2):
        start = next(rows)
        check((start["stage"], start["seed"], start["mode"], start["flip"], start["labels"])
              == ("start", seed, mode, flip, {w: CODES[w] for w in cohort.vocabulary(seed)}), "owner")
        speech, waves = {}, []
        for n in range(1, 13):
            wave = next(rows)
            check(wave["stage"] == "wave" and wave["wave"] == n, "wave number")
            teacher(wave, seed, flip, mode)
            waves.append(wave)
            if n not in (6, 12):
                continue
            mid = n == 6
            def take(t, block):
                row = next(rows)
                check((row["stage"], row["block"], row["key"]) == ("speech", block, t.key),
                      "missing, reordered or duplicate evaluation")
                verify_answer(row, t)
                if t.answer:
                    policy = {"unbound": "unbound", "phase": "phase"}.get(block, mode)
                    for i, decision in enumerate(row["paths"]):
                        check((decision["mask"] is not None) == active(policy, i),
                              "wrong inference mask schedule")
                speech.setdefault(block, {})[t.key] = row
                return row
            for t in cohort.held(seed, mid, flip):
                main = take(t, "mid" if mid else "final")
                if mid:
                    continue
                if mode == "bound" and seed in cohort.PRIMARY:
                    for block in ("unbound", "phase", "clock"):
                        alt = take(t, block)
                        check(main["paths"][0] == alt["paths"][0]
                              and main["sources"] == alt["sources"], "unmatched onset")
                if (seed in cohort.PRIMARY and len(main["paths"]) > 1
                        and len(main["paths"][1]["windows"]) == 2):
                    for block in ("source", "sham"):
                        other = take(t, block)
                        check(main["paths"][0] == other["paths"][0]
                              and main["sources"] == other["sources"]
                              and main["paths"][1]["windows"][0] == other["paths"][1]["windows"][0],
                              "retry not paired")
            if not mid:
                for t in cohort.negatives():
                    neg = take(t, "negative")
                    if mode == "bound" and seed in cohort.PRIMARY:
                        fallback = take(t, "fallback")
                        check(dict(neg, block="fallback") == fallback, "unauthorized change")
            done = next(rows)
            check(done["stage"] == "restored" and done["wave"] == n and done["owner"], "owner drift")
        end = next(rows)
        check(end["stage"] == "end", "truncated owner")
        owners.append(dict(start=start, speech=speech, waves=waves, end=end))
    done = next(rows)
    check(done["stage"] == "done" and all(o["start"]["initial"] == done["initial"] for o in owners)
          and next(rows, None) is None, "initialization or terminal")
    return setup, owners


def aggregate(rows):
    return dict(n=len(rows), exact=sum(map(exact, rows)),
                first=sum(r["ids"][:1] == r["expected"][:1] for r in rows),
                learned_eos=sum(r["finish"] == "learned_eos" for r in rows),
                unavailable=sum(r["finish"] == "no_mesh_event" for r in rows),
                early=sum(r["finish"] == "learned_eos" and len(r["ids"]) < len(r["expected"])
                          for r in rows),
                extra=sum(len([i for i in r["ids"] if i != EOS]) >= len(r["expected"]) for r in rows),
                ticks=sum(r["ticks"] for r in rows))


def summarize(owners, block):
    a, b = [o["speech"][block] for o in owners]
    check(a.keys() == b.keys(), "opposite length panel")
    joint = []
    for k in a:
        x, y = a[k], b[k]
        check(x["prompt"] == y["prompt"] and x["expected"][0] == y["expected"][0]
              and {len(x["expected"]), len(y["expected"])} == {2, 3}, "not opposite")
        if exact(x) and exact(y):
            joint.append(k)
    rows = [*a.values(), *b.values()]
    return dict(**aggregate(rows), joint=joint, pairs=len(joint),
                short=aggregate([r for r in rows if len(r["expected"]) == 2]),
                repeat=aggregate([r for r in rows if len(r["expected"]) == 3]))


def frontier(owners):
    out = summarize(owners, "final")
    acquired, lost, unsupported, silence, old, new, cost = [], [], [], [], [], [], []
    for flip, owner in enumerate(owners):
        s = owner["speech"]
        for k, r in s["mid"].items():
            if exact(r):
                acquired.append([flip, k])
                if not exact(s["final"][k]):
                    lost.append([flip, k])
        for k, r in s["negative"].items():
            if k == "silence":
                if not exact(r):
                    silence.append(flip)
            elif any(x != EOS for x in r["ids"]):
                unsupported.append([flip, k])
        for k, row in s["final"].items():
            (old if k[:-1]+"2" in s["mid"] else new).append(row)
        waves = owner["waves"]
        records = [r for w in waves for r in w["records"]]
        cost.append(dict(writes=sum(r["event"] for r in records), slots=len(records),
                         ticks=sum(w["ticks"] for w in waves),
                         path=[sum(r["delta"] for r in records if r["pos"] == i) for i in range(3)],
                         **owner["end"]))
    negative = aggregate([r for o in owners for r in o["speech"]["negative"].values()])
    return dict(**out, acquired=acquired, lost=lost, unsupported=unsupported, negatives=negative,
                silence_failed=silence, old=aggregate(old), new=aggregate(new), cost=cost)


def recovery(owners):
    rows = []
    for flip, o in enumerate(owners):
        s = o["speech"]
        for key in s.get("source", {}):
            group = [s[arm][key] for arm in ("final", "source", "sham")]
            retry = [r["paths"][1]["windows"][1] for r in group]
            matched = (all(w["ticks"] == retry[0]["ticks"] and abs(w["norm"]-retry[0]["norm"]) < 3e-6
                           for w in retry) and all(abs(w["angle"]-.35) < 2e-6 for w in retry[1:]))
            rows.append(dict(flip=flip, key=key, matched=matched,
                             event=[w["event"] for w in retry], exact=list(map(exact, group))))
    matched = [r for r in rows if r["matched"]]
    hits = [sum(r["exact"][i] for r in matched) for i in range(3)]
    passed = hits[1] > max(hits[0], hits[2]) and all(not any(r["exact"]) or r["exact"][1] for r in matched)
    return dict(opportunities=rows, matched=len(matched), hits=hits, passed=passed)


def dependency(owners, block):
    """Match the first two decisions before interpreting a changed winner."""
    counts = dict(cases=0, reached=0, event=0, different_drive=0, different_codec=0,
                  different_physical=0, different_read=0, different_scores=0,
                  different_winner=0, different_receipt=0, same_prefix=0)
    for o in owners:
        panels = o["speech"]
        for key, row in panels["final"].items():
            alt = panels[block][key]
            counts["cases"] += 1
            counts["different_receipt"] += row["receipt"] != alt["receipt"]
            if len(row["paths"]) < 2:
                continue
            p, q = row["paths"][1], alt["paths"][1]
            counts["reached"] += 1
            counts["same_prefix"] += p["prefix"] == q["prefix"]
            counts["event"] += p["event"] and q["event"]
            for field, column in (("delivered", "drive"), ("encoded", "codec"),
                                  ("physical", "physical"), ("read", "read"),
                                  ("scores", "scores"), ("winner", "winner")):
                counts["different_"+column] += p[field] != q[field]
            if block in ("unbound", "phase"):
                check(all(p[f] == q[f] for f in ("prefix", "mixture", "delivered",
                                                  "encoded", "windows", "physical")),
                      "changed upstream of binding")
    return counts


def contrast_panel(runs, matched):
    proposed, onset = (frontier(runs[m]) for m in ("contrast", "onset"))
    def successes(mode):
        return {(o["start"]["flip"], panel, key) for o in runs[mode]
                for panel in ("final", "negative")
                for key, row in o["speech"][panel].items() if exact(row)}
    now, before = successes("contrast"), successes("onset")
    passed = (matched and proposed["pairs"] >= 8 and proposed["negatives"]["exact"] == 8
              and len(proposed["acquired"]) == 8 and not proposed["lost"]
              and proposed["new"]["exact"] == 16 and not (before-now))
    return dict(matched=matched, gate=passed, gained=sorted(now-before),
                regressed=sorted(before-now), onset=onset, contrast=proposed)


def analyze(folder, followup=False, confirm=False, contrast=False):
    results, responses = {}, []
    seeds = cohort.CONFIRM if confirm else cohort.FOLLOWUP if followup else cohort.PRIMARY
    modes = ("unbound", "onset") if confirm else MODES + ("onset", "shared") if followup else MODES
    if contrast:
        seeds, modes = cohort.CONTRAST, ("onset", "contrast")
    for seed in seeds:
        runs, environments = {}, []
        for mode in modes:
            root = folder / f"contrast-{seed}" if contrast else folder
            path = root / f"{seed}-{mode}.log.gz"
            if not path.exists():
                path = root / f"{seed}-{mode}.log"
            if not contrast and not path.exists():
                path = (folder / f"confirm-{seed}" / f"{seed}-{mode}.log" if confirm else
                        folder / f"event-phase-{seed}-{mode}" / "experiment.log")
            setup, runs[mode] = read_log(path, seed, mode)
            environments.append({k: setup[k] for k in ("torch", "numpy", "source", "assets")})
            for o in runs[mode]:
                for block, trials in o["speech"].items():
                    for row in trials.values():
                        responses.append([seed, mode, o["start"]["flip"], block, row["key"],
                                          row["prompt"], " ".join(map(str, row["expected"])),
                                          " ".join(map(str, row["ids"])), row["output"], row["finish"],
                                          int(exact(row)), row["ticks"]])
        check(all(e == environments[0] for e in environments), "different runtimes")
        initials = [o["start"] for owners in runs.values() for o in owners]
        matched = all(all(r[k] == initials[0][k] for k in ("initial", "axes", "labels")) for r in initials)
        if contrast:
            results[seed] = contrast_panel(runs, matched)
            continue
        if confirm:
            onset, base = [frontier(runs[m]) for m in ("onset", "unbound")]
            passed = (matched and onset["pairs"] >= 8 and onset["pairs"] > base["pairs"]
                      and onset["negatives"]["exact"] == 8 and len(onset["acquired"]) == 8
                      and not onset["lost"] and onset["new"]["exact"] == 16)
            results[seed] = dict(matched=matched, gate=passed, onset=onset, unbound=base)
            continue
        if followup:
            panels = {m: frontier(pair) for m, pair in runs.items()}
            candidate = panels["shared"]
            passed = (matched and candidate["pairs"] >= 8 and
                      candidate["pairs"] > panels["unbound"]["pairs"] and
                      candidate["negatives"]["exact"] == 8 and
                      bool(candidate["acquired"]) and not candidate["lost"])
            results[seed] = dict(matched=matched, gate=passed, **panels)
            continue
        bound, control = [frontier(runs[m]) for m in MODES]
        phase = summarize(runs["bound"], "phase")
        safe = all(all(x in control[k] for x in bound[k]) for k in ("lost", "silence_failed", "unsupported"))
        gate = (matched and bound["pairs"] >= 8 and bound["pairs"] > max(control["pairs"], phase["pairs"])
                and safe)
        results[seed] = dict(matched=matched, gate=gate, bound=bound, control=control, phase=phase,
                             ablated=summarize(runs["bound"], "unbound"),
                             clock=summarize(runs["bound"], "clock"),
                             dependency={a: dependency(runs["bound"], a)
                                         for a in ("phase", "unbound", "clock")},
                             recovery={m: recovery(runs[m]) for m in MODES})
    if contrast:
        improved = (all(results[s]["gate"] for s in cohort.FRESH)
                    and any(results[s]["gained"] for s in cohort.FRESH))
        for seed in seeds:
            results[seed]["prospective"] = seed in cohort.FRESH
            results[seed]["fresh_improvement"] = improved if seed in cohort.FRESH else None
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow("seed training flip block key prompt expected_ids actual_ids output finish exact ticks".split())
    writer.writerows(responses)
    return {"results.json": json.dumps(results, indent=2, allow_nan=False)+"\n",
            "responses.csv": stream.getvalue()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, help="directory with <seed>-<mode>.log or .log.gz")
    cli.add_argument("--out", type=Path, help="destination for computed tables (default: log folder)")
    cli.add_argument("--check", action="store_true")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--followup", action="store_true")
    group.add_argument("--confirm", action="store_true")
    group.add_argument("--contrast", action="store_true")
    args = cli.parse_args()
    panel = "contrast" if args.contrast else "confirm" if args.confirm else "followup" if args.followup else "primary"
    target = args.out or (args.folder / panel)
    for name, result in analyze(args.folder, args.followup, args.confirm, args.contrast).items():
        if args.check:
            check((target/name).read_text() == result, "stale "+name)
        else:
            target.mkdir(parents=True, exist_ok=True)
            (target/name).write_text(result)
