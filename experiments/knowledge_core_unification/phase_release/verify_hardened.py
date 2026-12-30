"""Offline checks for complete native decisions. No torch or live model required."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
from pathlib import Path

import design
import inventory

ROOT = Path(__file__).resolve().parent
EOS = 50256
PRIMARY = "230821d10c50a5f9e26f502f4a79354e2f96d8f4"
CROSSOVER = "201b43ec6e4c9fa6006ed3900ac489a609d1765d"
MATCH = "64904a1fccb87899890e9a919afb9408943aebc6"
RUNTIME = "87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(s):
    return isinstance(s, str) and bool(re.fullmatch("[0-9a-f]{64}", s))


def pairs(items):
    result = dict(items)
    check(len(result) == len(items), "duplicate JSON key")
    return result


def decode(raw):
    def finite(x):
        y = float(x)
        check(math.isfinite(y), "non-finite JSON value")
        return y
    return json.loads(raw, object_pairs_hook=pairs, parse_float=finite, parse_constant=finite)


def load(meta):
    data = (ROOT/"receipts"/(meta["name"]+".jsonl.gz")).read_bytes()
    check(meta["conclusion"] == "success" and meta["exit"] == 0 and
          0 < meta["rss_mib"] <= 3584 and 0 < meta["seconds"] <= 3900 and
          hashlib.sha256(data).hexdigest() == meta["sha256"], "job integrity")
    return [decode(line) for line in gzip.decompress(data).splitlines()]


def qualify(sources, text, bank, teaching=False):
    for c, s in zip(design.parse(text), sources, strict=True):
        check(s["slot"] == list(c.key) and s["span"] == [c.start, c.end], "wrong source")
        status = "QUALIFIED"
        if c.place == "East" or bank == "revoke" and c.role == "receiver":
            status = "UNKNOWN"
        elif c.place == "West":
            status = "CONFLICT"
        elif c.role == "silence":
            status = "silence"
        check(s["status"] == status, "unexpected permit")
        allowed = status in ("QUALIFIED", "silence")
        check(("source" in s) == allowed and (not allowed or digest(s["source"])), "source permit")
        if status == "QUALIFIED" and not teaching:
            check(s["trace"] in ("missing", "ambiguous", "unique") and -1.001 <= s["resonance"] <= 1.001,
                  "missing CA3 decision")
            allowed = s["trace"] == "unique" and s["resonance"] >= .99999 and s["row"] is not None
        else:
            check("trace" not in s and "row" not in s, "ineligible trace read")
        check(("direction" in s) == allowed and (not allowed or digest(s["direction"])), "direction permit")


def rank(s, target):
    check(1 <= s["rank"] <= 50257 and 0 <= s["winner"] <= EOS and
          ((s["winner"] == target and s["rank"] == 1 and s["margin"] >= 0)
           or (s["winner"] != target and s["margin"] <= 0)), "winner or rank")
    if target == EOS:
        check(s["target_eos"] == 0, "EOS self margin")


def field(p, arm, prev, sources):
    check(all(digest(p[k]) for k in ("mixture", "delivered", "encoded")), "field fingerprint")
    peak = p["peak"]
    check(0 <= peak <= 1 and peak <= p["mass"]+1e-12 and 0 <= p["mass"] <= 64.+1e-12
          and 0 <= p["share"] <= 1 and
          abs(p["gain"]+math.expm1(-(peak/.29)**6)) < 1e-12, "gain")
    if prev is None:
        strengths = [math.exp(-.0065*s["span"][0]) for s in sources if "direction" in s]
        check("credit" not in p and abs(peak-max(strengths, default=0.)) < 1e-10
              and abs(p["mass"]-sum(strengths)) < 1e-10, "carrier initialization")
    else:
        check(0 <= p["credit"] <= 1.000001 and peak <= prev["peak"]+1e-12 and
              p["mass"] <= prev["mass"]+1e-12, "depletion")
    scale = .25+.75*p["gain"] if arm == "attenuate" else 1.
    check(0 <= p["norm_error"] < 3e-6 and abs(p["scale"]-scale) < 1e-10, "amplitude")
    check(all(abs(p[k]) < 1.000001 for k in ("hold_live", "hold_actual", "raw_actual")), "angle")
    if arm in ("hold", "attenuate"):
        check(abs(p["hold_actual"]-1.) < 3e-6, "unstable held angle")
    elif arm == "raw":
        check(abs(p["raw_actual"]-1.) < 3e-6, "raw turn")
    elif arm != "external" or p["pos"] < len(sources):
        check(abs(p["hold_live"]-p["hold_actual"]) < 3e-6, "unmatched rotation")


def wave(row, labels, seed, mode, n, panel=inventory):
    items = panel.schedule(seed, n)
    check(row["wave"] == n and row["tasks"] == [x.key for x in items] and row["ticks"] > 0, "curriculum")
    check(len(row["records"]) == row["dendritic"] == 20 and
          row["writes"] == sum(x["event"] for x in row["records"]), "teacher updates")
    it = iter(row["records"])
    for j, (t, src, reg) in enumerate(zip(items, row["sources"], row["traces"], strict=True)):
        qualify(src, t.prompt, "normal", True)
        targets = [labels[v] for v in t.answer]+[EOS]
        check(reg["length"] == len(targets) and reg["status"] in ("unique", "ambiguous")
              and reg["row"] >= 0, "trace registration")
        prev = None
        for i, target in enumerate(targets):
            p = next(it)
            check(p["task"] == j and p["pos"] == i and p["target"] == target and
                  p["prefix"] == targets[:i] and digest(p["delivered"]), "teacher prefix")
            if mode == "field":
                field(p, "live", prev, src)
            else:
                check(p["origin"] == ("release" if target == EOS else "slot"), "legacy teacher")
            check(p["delta"] >= 0 and p["event"] is (p["pre"] is not None) and p["ticks"] >= 0,
                  "teacher event")
            if p["event"]:
                check(p["delta"] > 0 and p["ticks"] > 0 and p["skip"] is None, "eventful update")
                rank(p["pre"], target)
            else:
                check(p["delta"] == 0 and p["ticks"] == 0 and
                      p["skip"] == "no_mesh_winner_event", "eventless update")
            prev = p


def speech(row, trial, labels, mode, arm, bank):
    check(row["key"] == trial.key and row["prompt"] == trial.prompt, "wrong held request")
    goal = None if trial.answer is None else [labels[v] for v in trial.answer]+[EOS]
    check(row["expected"] == goal and row["ticks"] > 0 and digest(row["receipt"])
          and digest(row["upstream"]), "response provenance")
    sources = row["sources"]
    if arm == "stock" or mode == "field" and trial.key == "silence":
        check(not sources, "unexpected source")
    else:
        qualify(sources, trial.prompt, bank)
    paths = row["paths"]
    check(1 <= len(paths) <= 3, "decision count")
    ids, ticks = [], []
    for i, p in enumerate(paths):
        check(p["pos"] == i and p["prefix"] == ids and digest(p["delivered"]), "free prefix")
        if mode == "field" and arm != "stock":
            field(p, arm, paths[i-1] if i else None, sources)
        else:
            origin = "native"
            if i < len(sources) and "direction" in sources[i]:
                origin = "slot"
            elif i >= len(sources) and sources and all("direction" in s for s in sources) and arm != "unforced":
                origin = arm
            check(p["origin"] == origin, "legacy phase")
        check(type(p["event"]) is bool and p["frames"] and p["recovery"] in (0, 1), "physical input")
        ticks.extend(p["frames"])
        if p["event"]:
            check(0 <= p["winner"] <= EOS and digest(p["feature"]) and
                  (p["winner"] == EOS) == (p["eos_rank"] == 1), "decoder feature")
            ids.append(p["winner"])
            if goal is not None and i < len(goal):
                rank(p["score"], goal[i])
                check(p["score"]["winner"] == p["winner"], "post-run winner")
        else:
            check(i == len(paths)-1 and "score" not in p and p["winner"] is None, "eventless decision")
        if ids and ids[-1] == EOS:
            check(i == len(paths)-1, "continued after EOS")
    finish = ("no_mesh_event" if not paths[-1]["event"] else
              "learned_eos" if ids[-1] == EOS else "token_budget")
    check(ids == row["ids"] and row["finish"] == finish and (finish != "token_budget" or len(ids) == 3)
          and ticks == sorted(set(ticks)) and len(ticks) <= row["ticks"], "free speech chronology")


def verify(rows, meta, panel=inventory):
    it = iter(rows)

    def take(stage):
        row = next(it, None)
        check(row and row["stage"] == stage, "missing or reordered "+stage)
        return row

    start, init = take("start"), take("init")
    seed, name_mode = start["seed"], start["mode"]
    mode = name_mode if panel is inventory else "field"
    tag = name_mode
    commit, run = (PRIMARY, 52660957042) if panel is inventory else (CROSSOVER, 52661662758)
    if panel is not inventory and meta["name"].endswith("-repair"):
        from match_initial import MISSING
        tag, commit, run = "repair", MATCH, 52665719839
        check(meta["initial"] == init["owner"] and
              name_mode == meta["mode"] == MISSING[seed][init["owner"]], "initial-state selection")
    check(mode in inventory.MODES and meta["name"] == f"{seed}-{tag}"
          and start["source"]["source_checkout_sha"] == meta["commit"]
          and meta["commit"] == commit
          and meta["run"] == run
          and start["source"]["runtime_source_sha256"] == RUNTIME
          and start["source"]["source_checkout_tracked_dirty"] is False
          and start["actor"] == inventory.FIRST[seed] and start["shape"] == [4, 256]
          and start["vocab"] == 50257, "wrong owner")
    labels = init["labels"]
    check(set(labels) == set(design.VALUES) and len(set(labels.values())) == 4 and
          all(0 <= v < EOS for v in labels.values()) and digest(init["owner"]), "vocabulary")
    blocks, owners, waves, registered = {}, {}, [], {}
    for n in range(1, 25):
        r = take("wave")
        wave(r, labels, seed, mode, n, panel)
        waves.append(r)
        for src, t in zip(r["sources"], r["traces"], strict=True):
            if len(src) == 1 and t["status"] == "unique":
                registered.setdefault(src[0]["source"], set()).add(t["row"])
        if n not in (12, 24):
            continue
        for name, arm, bank, trials in panel.blocks(name_mode, seed, n == 12):
            block = blocks[name] = {}
            for trial in trials:
                r = take("speech")
                check(r["block"] == name and trial.key not in block, "duplicate or misplaced trial")
                speech(r, trial, labels, mode, arm, bank)
                for s in r["sources"]:
                    if s.get("trace") == "unique" and "direction" in s:
                        check(s["row"] in registered.get(s["source"], ()), "unregistered CA3 row")
                block[trial.key] = r
            b = take("block")
            check(b["block"] == name and b["count"] == len(trials) and b["repeat"] == trials[0].key
                  and b["restored"] is True and digest(b["owner"]) and
                  b["owner"] == owners.setdefault(n, b["owner"]), "owner drift")
    end = take("end")
    check(end["total"] == sum(map(len, blocks.values())) and end["owner"] == owners[24]
          and end["installed"] is False and end["restored"] is True and next(it, None) is None,
          "incomplete terminal evidence")
    ref = blocks["live" if mode == "field" else "release"]
    for name, block in blocks.items():
        if name == "mid":
            continue
        base = blocks["denied"] if name in ("denied", "fallback") else ref
        for k, r in block.items():
            check(r["upstream"] == base[k]["upstream"] and r["ca3"] == base[k]["ca3"], "upstream drift")
    return blocks, waves
