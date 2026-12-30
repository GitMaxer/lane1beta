"""Audit the constant cardinality crossover separately from the primary gate."""
from __future__ import annotations

import json
from itertools import product

import inventory
from analyze import compare, csv_text, exact, metrics, training, trajectory_stats
from crossover import ARMS, MODES, Panel
from match_initial import MISSING
from verify import EOS, ROOT, check, decode, load, verify


def contrast(a, b):
    check(a["prompt"] == b["prompt"] and a["key"] == b["key"], "mismatched crossover")
    short, long = sorted((a, b), key=lambda r: len(r["expected"]))
    v = short["expected"][0]
    check(short["expected"] == [v, EOS] and long["expected"] == [v, v, EOS], "not opposed")
    p, q = short["paths"][0], long["paths"][0]
    same_axis = None
    if a["block"] != "stock":
        x, y = short["sources"][0], long["sources"][0]
        same_axis = "direction" in x and x["direction"] == y.get("direction")
        check(x["source"] == y["source"], "different input axis")
    return dict(same_axis=same_axis, same_upstream=a["upstream"] == b["upstream"],
                same_input=p["delivered"] == q["delivered"],
                same_feature=p["feature"] == q["feature"],
                first_both=short["ids"][:1] == long["ids"][:1] == [v],
                inverted=exact(short) and long["ids"][:2] == [v, v],
                short=exact(short), long=exact(long), joint=exact(short) and exact(long),
                same_answer=short["ids"] == long["ids"])


def rebuild():
    manifest = decode((ROOT/"cross_runs.json").read_bytes())
    all_names = {f"{s}-{m}" for s, m in product(inventory.SOURCE, MODES)}
    check(len(manifest) == len(all_names) and {m["name"] for m in manifest} == all_names
          and len({m["job_id"] for m in manifest}) == len(manifest), "incomplete crossover")
    by_name = {m["name"]: m for m in manifest}
    repairs = decode((ROOT/"match_runs.json").read_bytes())
    check(len(repairs) == len(MISSING) and
          {m["name"] for m in repairs} == {f"{s}-repair" for s in MISSING}, "missing matches")
    by_name.update({m["name"]: m for m in repairs})
    result = {}
    answers, contrasts, totals = [], [], []
    robust = True
    for seed in inventory.SOURCE:
        info = result[seed] = {}
        owners, initial, teachers = {}, {}, {}
        tags = (*MODES, "repair") if seed in MISSING else MODES
        for tag in tags:
            meta = by_name[f"{seed}-{tag}"]
            mode = meta["mode"] if tag == "repair" else tag
            rows = load(meta)
            panel = Panel(mode)
            panel.validate()
            blocks, waves = verify(rows, meta, panel)
            owners[tag] = blocks
            initial[tag] = rows[1]
            teachers[tag] = [(r["tasks"], r["sources"]) for r in waves]
            info[tag] = dict(mode=mode, initial=rows[1]["owner"], training=training(waves),
                             retention=compare({k: blocks["live"][k] for k in blocks["mid"]},
                                               blocks["mid"]), dynamics=trajectory_stats(blocks["live"]))
            for name, block in blocks.items():
                for k, r in block.items():
                    answers.append(dict(seed=seed, tag=tag, mode=mode, block=name, key=k, prompt=r["prompt"],
                                        expected=r["expected"], actual=r["ids"], output=r["output"],
                                        finish=r["finish"], exact=exact(r), ticks=r["ticks"],
                                        receipt=r["receipt"]))
        if seed in MISSING:
            for tag in MODES:
                check(MISSING[seed][initial[tag]["owner"]] != tag, "mismatched amendment origin")
        for series in ("original", "matched"):
            keys = list(MODES)
            if series == "matched" and seed in MISSING:
                keys[MODES.index(info["repair"]["mode"])] = "repair"
            x, y = keys
            same = initial[x] == initial[y]
            check(teachers[x] == teachers[y] and initial[x]["axes"] == initial[y]["axes"]
                  and initial[x]["labels"] == initial[y]["labels"], "unpaired stimuli")
            if series == "matched":
                check(same, "unpaired owners")
            pair = [owners[key] for key in keys]
            detail = info[series] = dict(tags=keys, identical_init=same)
            for arm in ("mid", *ARMS):
                a, b = [blocks[arm] for blocks in pair]
                pairs = []
                for k, r in a.items():
                    if k == "silence":
                        continue
                    c = contrast(r, b[k])
                    pairs.append(c)
                    contrasts.append(dict(series=series, seed=seed, block=arm, key=k, **c, forward=r["ids"],
                                          inverse=b[k]["ids"], forward_goal=r["expected"],
                                          inverse_goal=b[k]["expected"]))
                stats = {k: sum(bool(c[k]) for c in pairs) for k in pairs[0]}
                outcomes = [metrics(r) for block in (a, b) for r in block.values()]
                errors = {k: sum(s[k] for s in outcomes) for k in ("extra", "early", "no_event", "budget")}
                silence = sum(exact(block["silence"]) for block in (a, b))
                detail[arm] = dict(n=len(pairs), **stats, silence=silence, **errors)
                totals.append(dict(series=series, seed=seed, block=arm, **detail[arm]))
        live = info["matched"]["live"]["joint"]
        robust &= live >= 8 and live > info["matched"]["stock"]["joint"]
    report = dict(passed=robust, seeds=result)
    return {"cross_results.json": json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n",
            "cross_responses.csv": csv_text(answers), "cross_comparisons.csv": csv_text(contrasts),
            "cross_scores.csv": csv_text(totals)}


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    for name, text in rebuild().items():
        target = ROOT/name
        if args.check:
            check(target.read_bytes() == text.encode(), "stale table "+name)
        else:
            target.write_bytes(text.encode())
    print("Crossover gate", json.loads((ROOT/"cross_results.json").read_bytes())["passed"])
