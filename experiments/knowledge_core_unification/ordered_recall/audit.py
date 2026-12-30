"""Recompute the registered panel from complete native logs using NumPy and the standard library."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import design
from prompts import parse

EOS = 50256


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(s):
    return type(s) is str and len(s) == 64 and set(s) <= set("0123456789abcdef")


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def decode(line):
    def pairs(xs):
        d = dict(xs)
        require(len(d) == len(xs), "duplicate JSON key")
        return d

    def reject(s):
        raise ValueError("nonfinite JSON value: "+s)
    return json.loads(line, object_pairs_hook=pairs, parse_constant=reject)


def load(path):
    rows = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if "ORDERED337 " in line:
                rows.append(decode(line.split("ORDERED337 ", 1)[1]))
            elif line.startswith("{"):
                rows.append(decode(line))
    return rows


def geometry(path, mode):
    if path["pos"] != 1 or path["origin"] == "native":
        require("turn" not in path, "off-position change")
        return
    c, measured, theta = (path[k] for k in ("before", "after", "turn"))
    require(all(finite(x) for x in (c, measured, theta, path["norm_error"]))
            and 0 <= path["norm_error"] < 3e-6 and abs(c) <= 1+1e-10
            and abs(measured) <= 1+1e-10, "invalid geometry")
    r = math.sqrt(max(0., 1-c*c))
    require(path["status"] == ("collinear" if r <= 1e-6 else "paired"), "incorrect tangent")
    angle = .125 if mode.startswith("small") else math.atan2(4*r, 1+4*c)
    if mode == "off" or r <= 1e-6:
        angle = 0.
    expected = c*math.cos(angle)
    if not mode.endswith("sham"):
        expected += r*math.sin(angle)
    require(abs(angle-theta) < 3e-6 and abs(expected-measured) < 3e-6, "unmatched rotation")
    require(digest(path["mixture"]) and digest(path["presented"]), "missing rotation fingerprints")


def validate_score(s, target):
    require(type(s["rank"]) is int and 1 <= s["rank"] <= 50257 and type(s["winner"]) is int
            and 0 <= s["winner"] <= EOS and finite(s["target_eos"]) and finite(s["margin"]),
            "invalid full vocabulary read")
    require((s["winner"] == target and s["rank"] == 1 and s["margin"] >= 0)
            or (s["winner"] != target and s["margin"] <= 0), "rank or winner")
    if target == EOS:
        require(s["target_eos"] == 0, "EOS self margin")


def source(prompt, sources, operation, *, teaching=False):
    if operation == "stock":
        require(sources == [], "stock received a source")
        return []
    flags = []
    for c, s in zip(parse(prompt), sources, strict=True):
        require(s["slot"] == list(c.key) and s["span"] == [c.start, c.end], "wrong source")
        status = "QUALIFIED"
        if c.role in ("copy", "silence"):
            status = c.role
        if c.place == "East" or operation == "revoke" and c.role == "receiver":
            status = "UNKNOWN"
        if c.place == "West":
            status = "CONFLICT"
        require(s["status"] == status, "unexpected permit")
        valid = status not in ("UNKNOWN", "CONFLICT")
        require(("source" in s) == valid and (not valid or digest(s["source"])), "unlicensed source")
        if valid and not teaching and status == "QUALIFIED":
            require(finite(s["resonance"]) and s["trace"] in ("missing", "ambiguous", "unique"),
                    "missing CA3 decision")
            valid = s["trace"] == "unique" and s["resonance"] >= .99999 and s["row"] is not None
        else:
            require("trace" not in s and "row" not in s, "ineligible trace read")
        require(("direction" in s) == valid and (not valid or digest(s["direction"])), "direction authority")
        flags.append(valid)
    return flags


def wave_receipts(row, labels, mode, items=None):
    wave = row["wave"]
    items = design.lessons(wave) if items is None else items
    require(row["tasks"] == [x.key for x in items] and row["ticks"] > 0, "wrong lessons")
    actual = iter(row["records"])
    for i, (trial, src, t) in enumerate(zip(items, row["sources"], row["traces"], strict=True)):
        source(trial.prompt, src, "normal", teaching=True)
        targets = [labels[v] for v in trial.answer]+[EOS]
        require(t["length"] == len(targets) and t["status"] in ("unique", "ambiguous")
                and type(t["row"]) is int and t["row"] >= 0, "training trace")
        for pos, target in enumerate(targets):
            p = next(actual, None)
            require(p and p["pos"] == pos and p["task"] == i and p["target"] == target
                    and p["prefix"] == targets[:pos], "unmatched credit")
            require(p["origin"] == ("release" if target == EOS else "slot")
                    and digest(p["delivered"]), "wrong teacher phase")
            geometry(p, "aligned" if mode == "focus" else "off")
            require(finite(p["delta"]) and p["delta"] >= 0 and type(p["event"]) is bool
                    and p["event"] == (p["pre"] is not None) and p["ticks"] >= 0, "credit event")
            if p["event"]:
                validate_score(p["pre"], target)
            else:
                require(p["delta"] == 0 and p["ticks"] == 0, "invented update")
    require(next(actual, None) is None and row["writes"] == sum(x["event"] for x in row["records"])
            and row["dendritic"] == len(row["records"]), "teacher accounting")


def speech(row, trial, labels, mode, end, operation):
    require(row["key"] == trial.key and row["prompt"] == trial.prompt, "wrong held request")
    goal = None if trial.answer is None else [labels[v] for v in trial.answer]+[EOS]
    require(row["expected"] == goal and row["ticks"] > 0 and digest(row["receipt"])
            and digest(row["upstream"]), "invalid response provenance")
    flags = source(trial.prompt, row["sources"], operation)
    steps = row["paths"]
    require(1 <= len(steps) <= 3, "incorrect decision count")
    ids = []
    ticks = []
    for i, p in enumerate(steps):
        require(p["pos"] == i and p["prefix"] == ids and digest(p["delivered"]), "bad prefix")
        origin = "native"
        if i < len(flags) and flags[i]:
            origin = "slot"
        elif i >= len(flags) and flags and all(flags) and end != "unforced":
            origin = end
        require(p["origin"] == origin, "unlicensed phase")
        geometry(p, mode)
        require(type(p["event"]) is bool and p["frames"] and p["recovery"] in (0, 1), "physical input")
        ticks.extend(p["frames"])
        if p["event"]:
            require(type(p["winner"]) is int and 0 <= p["winner"] <= EOS and digest(p["feature"]),
                    "missing decoder feature")
            ids.append(p["winner"])
            if goal is not None and i < len(goal):
                validate_score(p["score"], goal[i])
                require(p["score"]["winner"] == p["winner"], "post-run winner mismatch")
        else:
            require(i == len(steps)-1 and "score" not in p, "continued without event")
        if ids and ids[-1] == EOS:
            require(i == len(steps)-1, "continued after EOS")
    finish = ("no_mesh_event" if not steps[-1]["event"] else
              "learned_eos" if ids[-1] == EOS else "token_budget")
    require(ids == row["ids"] and row["finish"] == finish and (finish != "token_budget" or len(ids) == 3)
            and ticks == sorted(set(ticks)) and len(ticks) <= row["ticks"], "free speech chronology")
    return row


def outcome(r):
    expected, ids = r["expected"], r["ids"]
    if expected is None:
        return "unscored"
    if expected == ids and r["finish"] == "learned_eos":
        return "exact"
    for i, wanted in enumerate(expected):
        if i >= len(ids):
            return "missing_"+str(i+1)
        if ids[i] != wanted:
            if ids[i] == EOS:
                return "early_"+str(i+1)
            if wanted == EOS:
                return "repeat" if i and ids[i] == ids[i-1] else "extra"
            return "wrong_"+str(i+1)
    raise ValueError("unscored tail")


def exact(r):
    return outcome(r) == "exact"


def compare_arms(groups):
    ref = groups["aligned"]
    # Preserve the physical first decision across angles and both initial decisions across endings.
    for block in ("off", "sham", "small", "small_sham", "hold", "unforced", "revoke"):
        for key, row in groups[block].items():
            a = ref[key]
            require(a["upstream"] == row["upstream"] and a["ca3"] == row["ca3"], "upstream drift")
            if block == "revoke" and key.startswith("B"):
                continue
            n = 2 if block in ("hold", "unforced") and len(a["expected"]) == 3 else 1
            require(a["paths"][:n] == row["paths"][:n], "early divergence")
            if block == "revoke" and len(a["expected"]) == 2:
                require(a["paths"] == row["paths"] and a["ids"] == row["ids"], "A changed after B revoke")
            if block in ("off", "sham", "small", "small_sham") and len(a["paths"]) >= 2:
                actual, control = a["paths"][1], row["paths"][1]
                for field in ("mixture", "before", "delivered"):
                    require(actual.get(field) == control.get(field), "different pre-turn exposure")
    for key, row in groups["denied"].items():
        other = groups["fallback"][key]
        for field in ("ids", "finish", "ticks", "receipt", "output", "paths", "upstream"):
            require(row[field] == other[field], "unauthorized behavior")


def audit(rows):
    items = iter(rows)

    def take(name):
        r = next(items, None)
        require(r is not None and r["stage"] == name, "missing or reordered "+name)
        return r

    start, init = take("start"), take("init")
    seed, mode, src = start["seed"], start["mode"], start["source"]
    require(seed in design.SEEDS and mode in design.TEACH and start["vocab"] == 50257
            and start["shape"] == [4, 256] and start["counts"] == design.validate(), "invalid run")
    require(src["source_checkout_tracked_dirty"] is False
            and src["runtime_source_sha256"] == "87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71"
            and len(src["source_checkout_sha"]) == 40, "wrong native runtime")
    labels = init["labels"]
    require(digest(init["owner"]) and set(labels) == set(design.VALUES)
            and len(set(labels.values())) == 4 and all(0 <= n < EOS for n in labels.values()), "labels")
    groups, waves, observed = {}, [], defaultdict(set)

    def read_block(name, turn, end, op, trials, owner):
        g = {}
        for trial in trials:
            r = take("speech")
            require(r["block"] == name and trial.key not in g, "duplicate response")
            g[trial.key] = speech(r, trial, labels, turn, end, op)
            for s in r["sources"]:
                if "row" in s and "direction" in s:
                    require(s["row"] in observed[tuple(s["slot"])], "no single-fact registration at row")
        b = take("block")
        require(b["owner"] != init["owner"] and digest(b["owner"]) and b["restored"] is True
                and (owner is None or b["owner"] == owner) and b["block"] == name
                and b["count"] == len(trials) and b["repeat"] == trials[0].key, "block integrity")
        groups[name] = g

    for wave in range(1, design.WAVES+1):
        row = take("wave")
        require(row["wave"] == wave, "training order")
        wave_receipts(row, labels, mode)
        waves.append(row)
        for srcs, trace in zip(row["sources"], row["traces"]):
            if len(srcs) == 1 and srcs[0]["status"] == "QUALIFIED" and trace["status"] == "unique":
                observed[tuple(srcs[0]["slot"])].add(trace["row"])
        if wave == 4:
            read_block("prior", "off", "release", "early", design.prior(), None)
    owner = take("trained")["owner"]
    for args in design.blocks():
        read_block(*args, owner)
    last = take("end")
    require(next(items, None) is None and last["owner"] == owner and last["restored"] is True
            and last["installed"] is False
            and last["total"] == sum(map(len, groups.values())) == 230, "end state")
    compare_arms(groups)
    return dict(seed=seed, mode=mode, start=start, init=init["owner"], labels=labels, owner=owner,
                groups=groups, waves=waves, registered=len(observed))


def matrix(folder):
    files = sorted(Path(folder).glob("*.jsonl"))
    require(len(files) == 6, "six jobs required")
    result = {}
    for path in files:
        job = audit(load(path))
        key = job["seed"], job["mode"]
        require(key not in result and path.stem == f"{key[0]}-{key[1]}", "job identity")
        result[key] = job
    require({j["start"]["source"]["source_checkout_sha"] for j in result.values()} ==
            {"5f1cf31000c76f84ee78b2e7c5945f337b4aec09"},
            "mixed source revisions")
    require(len({tuple(sorted(j["labels"].items())) for j in result.values()}) == 1, "inconsistent IDs")
    return result
