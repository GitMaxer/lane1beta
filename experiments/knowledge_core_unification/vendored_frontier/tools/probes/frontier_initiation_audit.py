"""Audit 03.3.4 native receipts and compute the locked decision. No Torch import."""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median

from tools.probes import frontier_exposure as exposure
from tools.probes.frontier_bidirectional_panel import WORDS
from tools.probes.frontier_geometry_audit import keyed, one, require
from tools.probes.frontier_initiation import ARMS, CONTROL_ARMS, DEGREES
from tools.probes.frontier_initiation_panel import SEEDS, cohort, lexicon, probes
from tools.probes.frontier_sparse_audit import PIN

MARK = "FRONTIER0334 "
EOS = 50256
OBS = ("ids", "output", "ticks", "steps", "ca3", "upstream", "receipt", "finish",
       "rank", "worst", "gap", "margin", "target_eos", "exact")
RUNTIME = "87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71"


def parse(text):
    return [json.loads(l.split(MARK, 1)[1]) for l in text.splitlines() if MARK+"{" in l]


def sha(x):
    return isinstance(x, str) and bool(re.fullmatch("[0-9a-f]{64}", x))


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def validate_observation(r, t, arm, labels):
    require((r["key"], r["prompt"], r["task"], r["arm"]) == (t.key, t.prompt, t.task, arm),
            "stimulus mismatch")
    ids, steps = r["ids"], r["steps"]
    require(1 <= len(steps) <= 3 and sha(r["receipt"]) and sha(r["upstream"])
            and isinstance(r["output"], str) and type(r["ticks"]) is int
            and isinstance(r["ca3"], list), "invalid observation")
    finish = None
    committed, frames = [], []
    for s in steps:
        require(finish is None and type(s["event"]) is bool and sha(s["feature"]) and sha(s["query"])
                and type(s["recovery"]) is int and s["recovery"] in (0, 1), "step after stop or bad hash")
        f = s["frames"]
        require(f and all(type(v) is int for v in f) and f == list(range(f[0], f[-1]+1))
                and (not frames or frames[-1] < f[0]), "invalid physical frames")
        frames.extend(f)
        if s["event"]:
            w = s["winner"]
            require(type(w) is int and 0 <= w <= EOS and type(s["eos_rank"]) is int
                    and 1 <= s["eos_rank"] <= EOS+1 and finite(s["eos"])
                    and (w == EOS) == (s["eos_rank"] == 1) == (s["eos"] > 0),
                    "EOS receipt")
            committed.append(w)
            if w == EOS:
                finish = "learned_eos"
        else:
            require(all(s[k] is None for k in ("winner", "eos", "eos_rank")), "fabricated read")
            finish = "no_mesh_event"
    require(frames[-1]-frames[0]+1 <= r["ticks"] and ids == committed
            and ((finish is None and len(steps) == 3 and r["finish"] == "token_budget")
                 or (finish is not None and r["finish"] == finish)), "commit or clock mismatch")
    expected = [labels[w] for w in t.answer]+[EOS]
    require(r["exact"] is (None if t.task == "fallback" else ids == expected), "false score")
    if t.answer and steps[0]["event"]:
        require(type(r["rank"]) is int and type(r["worst"]) is int and
                1 <= r["rank"] <= r["worst"] <= EOS+1 and finite(r["target_eos"])
                and finite(r["margin"]) and (r["margin"] >= 0) == (r["rank"] == 1)
                and (r["margin"] <= 0 or ids[0] == expected[0])
                and (ids[0] != expected[0] or r["rank"] == 1)
                and r["margin"] <= r["target_eos"]+1e-5, "invalid target rank")
        if ids[0] == EOS:
            require(abs(r["margin"]-r["target_eos"]) < 1e-5, "wrong stop lead")
        require((t.foil is None and r["gap"] is None) or
                (t.foil is not None and finite(r["gap"]) and r["margin"] <= r["gap"]+1e-5),
                "bad alternative comparison")
    else:
        require(all(r[k] is None for k in ("rank", "worst", "gap", "target_eos", "margin")),
                "unavailable scores")


def validate(r, t, arm, labels):
    validate_observation(r, t, arm, labels)
    route = r["route"]
    if arm == "stock":
        require(route == {"status": "stock"}, "stock intervention")
    elif route["status"] == "addressed":
        require(route["source"] in ("left", "right") and route["row"] in (0, 1), "bad address")
        if arm == "half":
            require(finite(r["cosine"]) and 0 <= r["cosine"] <= 1+1e-10, "bad midpoint")
        elif arm != "dual":
            angle = math.radians(0 if arm == "axis" else DEGREES.get(arm, 30))
            sign = -1 if arm == "opposite" else 1
            require(math.isclose(r["cosine"], sign*math.cos(angle), abs_tol=1e-9)
                    and math.isclose(r["common"], 0 if arm == "sham" else math.sin(angle),
                                     abs_tol=1e-9), "incorrect angle")
    else:
        require(route["status"] in ("weak", "multiple", "ambiguous", "unsupported", "missing"),
                "unknown fallback")


def aligned(r, t):
    z = r["route"]
    return z["status"] == "addressed" and z["source"] == t.source and z["row"] == t.row


def same(a, b):
    return all(a[k] == b[k] for k in OBS)


def check_match(items, t):
    rows = list(items.values())
    require(all((r["upstream"], r["ca3"]) == (rows[0]["upstream"], rows[0]["ca3"]) for r in rows),
            "upstream state changed")
    axis, start = items["axis"], items["start"]
    require(all(r["route"] == axis["route"] for a, r in items.items() if a != "stock"),
            "inconsistent addresses")
    if "sustain" in items:
        require(start["steps"][0] == items["sustain"]["steps"][0], "timing mismatch")
    if axis["route"]["status"] == "addressed":
        for arm, r in items.items():
            ref = r if arm in ("half", "dual", "stock", "sustain") else axis
            require(all(s["query"] == ref["steps"][0]["query"] for s in r["steps"][1:]),
                    "wrong persistence")
    if t.task == "fallback":
        return axis["route"]["status"] != "addressed" and all(same(r, rows[0]) for r in rows)
    return True


def stats(group, trials, labels):
    xs = [group[t.key] for t in trials]
    yes = {r["key"] for r in xs if r["exact"]}
    left = [t for t in trials if t.source == "left"]
    scenes = {t.key.rsplit(".", 2)[0] for t in left}
    started = [r for t, r in zip(trials, xs, strict=True) if r["ids"][:1] == [labels[t.answer[0]]]]
    return dict(n=len(xs), exact=len(yes), forward=sum(t.key in yes for t in left),
                reverse=sum(t.source == "right" and t.key in yes for t in trials),
                pairs=sum(t.key in yes and t.mate in yes for t in left),
                scenes=sum(all(t.key in yes for t in trials if t.key.startswith(k+".")) for k in scenes),
                addressed=sum(aligned(r, t) for t, r in zip(trials, xs, strict=True)),
                first=sum(r["steps"][0]["event"] for r in xs),
                absent=sum(r["finish"] == "no_mesh_event" for r in xs),
                recovery=sum(s["recovery"] for r in xs for s in r["steps"]),
                ticks=sum(r["ticks"] for r in xs), correct_start=len(started),
                termination_errors=len(started)-len(yes),
                immediate=sum(r["ids"] == [EOS] for r in xs),
                second=sum(r["ids"] == [EOS] and r["rank"] == r["worst"] == 2 for r in xs),
                positive=sum(r["gap"] is not None and r["gap"] > 0 for r in xs),
                copies=sum(r["ids"][:1] == [labels[t.cue]] for t, r in zip(trials, xs, strict=True)),
                foil=sum(r["ids"] == [labels[t.foil], EOS] for t, r in zip(trials, xs, strict=True)))


def contrast(start, axis, trials):
    pairs = [(start[t.key], axis[t.key]) for t in trials]
    joint = [(r, s) for r, s in pairs if r["steps"][0]["event"] and s["steps"][0]["event"]]
    diff = [r["target_eos"]-s["target_eos"] for r, s in joint]
    return dict(joint=len(joint), margin_up=sum(x > 0 for x in diff),
                margin_down=sum(x < 0 for x in diff), median=median(diff) if diff else None,
                gained=[r["key"] for r, s in pairs if r["exact"] and not s["exact"]],
                lost=[r["key"] for r, s in pairs if not r["exact"] and s["exact"]],
                rescued=sum(r["exact"] and s["ids"] == [EOS] for r, s in pairs),
                new_stops=sum(r["ids"] == [EOS] and s["ids"] != [EOS] for r, s in pairs))


def audit(rows, seed, order=None):
    side = order is not None
    counts = dict(start=1, labels=1, train=6 if side else 3, trained=2 if side else 1,
                  response=182 if side else 252, repeat=2 if side else 12, end=1)
    require(Counter(r["stage"] for r in rows) == counts, "wrong stage count")
    start, end = one(rows, "start"), one(rows, "end")
    source = start["source"]
    arms = ("axis", "start") if side else ARMS
    require(start["seed"] == seed == end["seed"] and start["arms"] == list(arms)
            and start["pin"] == PIN and start["vocab"] == 50257 and start["shape"] == [4, 256]
            and source["source_checkout_tracked_dirty"] is False
            and re.fullmatch("[0-9a-f]{40}", source["source_checkout_sha"])
            and source["runtime_source_sha256"] == RUNTIME and sha(source["diagnostic_source_sha256"]),
            "source mismatch")
    if side:
        require(seed in exposure.SEEDS and order in exposure.ORDERS and start["order"] == order, "order")
    else:
        require(start["cohort"] == cohort(seed), "cohort")
    labels = one(rows, "labels")["mapping"]
    require(set(labels) == set(WORDS) and len(set(labels.values())) == len(WORDS)
            and all(type(x) is int and 0 <= x < EOS for x in labels.values()), "label map")
    sizes = exposure.SIZES if side else (24, 24, 24)
    train = keyed([r for r in rows if r["stage"] == "train"], range(1, len(sizes)+1), "wave")
    require(all(r["presentations"] == sizes[i-1] and min(r["mesh"], r["dendritic"], r["ticks"]) > 0
                for i, r in train.items()), "training mismatch")
    trained = [r for r in rows if r["stage"] == "trained"]
    require(all(sha(r["owner"]) for r in trained) and (not side or [r["wave"] for r in trained] == [3, 6])
            and trained[-1]["owner"] == end["owner"] and end["total"] == counts["response"]
            and end["restored"] is True and end["installed"] is False, "restoration")
    panel = list(exposure.trials() if side else probes(seed))
    lexical = list(exposure.lexicon() if side else lexicon(seed))
    trials = [t for t in panel if t.task == "relation"]
    repeats = keyed([r for r in rows if r["stage"] == "repeat"], arms, "arm")
    require(all(r["identical"] is True and r["key"] == trials[0].key for r in repeats.values()),
            "unstable repeat")
    blocks = {}
    controls = ("middle", "before", "after") if side else ("before", "after")
    for block in (*controls, *arms):
        arm = {"middle": "stock", "before": "stock", "after": "start"}.get(block, block)
        active = lexical if block in controls else panel if block in CONTROL_ARMS else trials
        sub = [r for r in rows if r["stage"] == "response" and r["block"] == block]
        group = keyed(sub, [t.key for t in active], "key")
        for t in active:
            validate(group[t.key], t, arm, labels)
        blocks[block] = group
    require(all(same(r, blocks["after"][k]) and blocks["after"][k]["route"]["status"] == "unsupported"
                for k, r in blocks["before"].items()), "lexical drift")
    fallback = {}
    for t in panel:
        ok = check_match({a: blocks[a][t.key] for a in arms if t.key in blocks[a]}, t)
        if t.task == "fallback":
            fallback[t.key] = ok
    words = {a: [k for k, r in blocks[a].items() if r["exact"]] for a in controls}
    report = dict(seed=seed, order=order, source=source, labels=labels, training=list(train.values()),
                  owner=end["owner"], lexical=words, qualified=len(words["before"]) == len(lexical),
                  fallback=fallback, arms={a: stats(blocks[a], trials, labels) for a in arms},
                  versus_axis=contrast(blocks["start"], blocks["axis"], trials))
    if side:
        report["groups"] = {a: {name: sum(blocks[a][t.key]["exact"] for t in trials if t.answer[0] in ws)
                                for name, ws in (("old", WORDS[:4]), ("new", WORDS[4:]))} for a in arms}
    else:
        report["instructions"] = {
            a: {task: sum(blocks[a][t.key]["exact"] for t in panel if t.task == task)
                for task in ("silence", "two")} for a in CONTROL_ARMS}
        report["versus_sustain"] = contrast(blocks["start"], blocks["sustain"], trials)
    return report


def combine(jobs, side=False):
    expected = ([(s, o) for s in exposure.SEEDS for o in exposure.ORDERS]
                if side else [(s, None) for s in SEEDS])
    require([(r["seed"], r["order"]) for r in jobs] == expected, "job identity/order")
    require(all(r["source"] == jobs[0]["source"] and r["labels"] == jobs[0]["labels"] for r in jobs),
            "mixed sources or labels")
    if side:
        def score(j, ws):
            return sum(k.split(".")[0] in ws for k in j["lexical"]["before"])
        improves = all(score(i, WORDS) > score(b, WORDS)
                       and all(score(i, w) >= score(b, w) for w in (WORDS[:4], WORDS[4:]))
                       for b, i in zip(jobs[::2], jobs[1::2], strict=True))
        return dict(jobs=jobs, benefit=improves, install_authorized=False)
    qualified = [j for j in jobs if j["qualified"]]
    checks = dict(fresh=sum(j["seed"] >= 1893 for j in qualified) >= 2,
                  pairs=sum(j["arms"]["start"]["pairs"]-j["arms"]["axis"]["pairs"]
                            for j in qualified) > 0,
                  stops=all(any(j["versus_axis"]["rescued"] > 0 for j in qualified
                                if (j["seed"] >= 1893) == fresh) for fresh in (False, True)),
                  events=all(j["arms"]["start"]["first"] == 16 for j in qualified),
                  no_losses=all(not j["versus_axis"]["lost"] for j in qualified),
                  no_pair_loss=all(j["arms"]["start"]["pairs"] >= j["arms"]["axis"]["pairs"]
                                   for j in qualified),
                  beats_controls=all(j["arms"]["start"]["exact"] > j["arms"][arm]["exact"]
                                     for j in qualified for arm in ("minus", "sham", "opposite")))
    single = all(checks.values())
    instruction = all(j["instructions"]["start"] == {"silence": 4, "two": 4} for j in qualified)
    fallback = all(all(j["fallback"].values()) for j in jobs)
    return dict(jobs=jobs, qualified=[j["seed"] for j in qualified], checks=checks,
                single_word=single, instructions=instruction, safe_fallback=fallback,
                advance=single and instruction and fallback, install_authorized=False)


def read(paths, side=False):
    rows = [parse(p.read_text(encoding="utf-8")) for p in paths]
    expected = ([(s, o) for s in exposure.SEEDS for o in exposure.ORDERS]
                if side else [(s, None) for s in SEEDS])
    return rows, combine([audit(rs, *pair) for rs, pair in zip(rows, expected, strict=True)], side)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("logs", nargs="+", type=Path)
    cli.add_argument("--exposure", action="store_true")
    args = cli.parse_args()
    print(json.dumps(read(args.logs, args.exposure)[1], indent=2, allow_nan=False))
