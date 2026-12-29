"""Reconcile a complete wake experiment with standard-library checks only."""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import mean

from tools.probes.swr.audit import check_plan, check_rollout, check_sleep, require
from tools.probes.swr.priority import forgetting


def check_fit(mode, fit, start, end, samples, replay):
    if mode == "native":
        require(fit is None and start == end, "unexpected native fit")
        return
    latest = samples[-1]["records"]
    counts = {k: sum(k in b["complete"] for b in (samples[-1:] if mode == "single" else samples))
              for k in latest}
    positions = [p for r in latest.values() for p in r["positions"]]
    require(fit["before"] == start and fit["after"] == end and fit["replay"] == replay
            and fit["anchors"] == [k for k in latest if k not in replay]
            and fit["counts"] == counts and math.isclose(fit["mass"], 20.)
            and fit["columns"] == sorted({p["target"] for p in positions})
            and fit["frozen_before"] == fit["frozen_after"], "wrong fit support or dose")
    old, installed = fit["original"], fit["installed"]
    require(old == [p["margin"] for p in positions] and len(old) == len(installed)
            and all(math.isfinite(x) for x in old+installed)
            and all(y >= .5*x for x, y in zip(old, installed) if x > 0)
            and 0 <= fit["movement"] <= fit["cap"] + 1e-5 and 0 < fit["scale"] <= 1
            and fit["fraction"] in (1., .5, .25, .125, .0625, .03125, 0.)
            and (fit["movement"] == 0) == (start == end)
            and fit["skip"] == (None if fit["movement"] else "no_safe_step"),
            "invalid installed fit")
    axis = fit["axis"]
    if mode == "stable" and fit["movement"]:
        require(axis and axis["pairs"] == sum(counts.values())-len(latest)
                and 0 < axis["protected_rank"] <= len(old) and 0 <= axis["max_overlap"] < 1e-5
                and 0 < axis["fraction"] <= 1.000001, "unprotected decoder axis")
    else:
        require(axis is None, "unexpected decoder projection")


def check_protection(panel, name, cases, owner):
    train = [q for q in cases.values() if q["split"] == "train"]
    expected = train
    if name == "cross":
        expected = []
        for i in range(2):
            here = [q for q in train if q["pair"].endswith(f"-{i}")]
            nouns = sorted({q["prompt"].split()[2-i] for q in train if q not in here})
            for q in here:
                for noun in nouns:
                    words = q["prompt"].split()
                    words[i+1] = noun
                    expected.append(dict(q, key=q["key"]+"-"+noun, pair=q["pair"]+"-"+noun,
                                         prompt=" ".join(words), contrast="recombined"))
        require(len(expected) == 16 and len({q["prompt"] for q in [*expected, *cases.values()]}) == 32,
                "contaminated recombinations")
    require(panel["name"] == name and panel["before"] == panel["after"] == owner
            and panel["cases"] == expected and set(panel["rows"]) == {q["key"] for q in expected},
            "wrong protection panel")
    admitted = {}
    for q in expected:
        row = panel["rows"][q["key"]]
        if check_rollout(row, q, owner["tick"]) and all(p["margin"] > 0 for p in row["full_rank"]):
            admitted[q["key"]] = row["full_rank"]
    require(panel["admitted"] == list(admitted), "unconfirmed protection pair")
    return admitted


def check_guard(fit, proposal, end, samples, extra, *, rescored=()):
    require(fit["proposal"] == proposal and end == fit["after"]
            and 0 <= fit["movement"] <= proposal["movement"]+1e-5
            and (fit["movement"] == 0) == (end == proposal["before"])
            and fit["skip"] in ("no_certified_step", proposal["skip"])
            and 0 <= fit["steps"] <= 256, "proposal or movement mismatch")
    abstain = fit["skip"] == "no_certified_step"
    require(not abstain or fit["movement"] == 0, "write after abstention")
    groups = {name: {k: b["records"][k]["positions"] for k in b["complete"]}
              for name, b in zip(("first", "middle", "last"), samples)}
    groups.update(extra)
    stats = {}
    checks = iter(fit["checks"])
    last = iter(proposal["installed"])
    for source, pairs in groups.items():
        counts = dict(positions=0, protected=0, violations=0, lost=0, residual=0)
        for key, positions in pairs.items():
            for pos, ref in enumerate(positions):
                r = next(checks, None)
                require(r and (r["source"], r["key"], r["position"]) == (source, key, pos)
                        and r["target"] == ref["target"] and r["feature"] == ref["feature_sha256"]
                        # A prior night's features use today's projector.
                        and ((source, key) in rescored or
                             math.isclose(r["before"], ref["margin"], abs_tol=2e-6))
                        and all(math.isfinite(r[k]) for k in ("before", "proposed", "installed"))
                        and 0 <= r["rival"] < 50257 and r["rival"] != r["target"],
                        "wrong guard receipt")
                if source == "last":
                    require(r["proposed"] == next(last), "wrong last-state proposal")
                floor = max(0., .5*r["before"])
                if source in extra:
                    floor = max(floor, .35 if pos == 0 else .5)
                elif source == "last":
                    floor = max(floor, .5*r["proposed"])
                require(r["floor"] == floor and (not abstain or r["installed"] == r["before"])
                        and (not floor or abstain or r["installed"] >= floor),
                        "invalid guard floor or installed margin")
                counts["positions"] += 1
                counts["protected"] += int(floor > 0)
                counts["violations"] += int(floor > 0 and r["proposed"] < floor)
                counts["lost"] += int(r["before"] > 0 and r["proposed"] <= 0)
                counts["residual"] += int(floor > 0 and r["installed"] < floor)
        stats[source] = counts
    require(next(checks, None) is None and next(last, None) is None, "extra guard evidence")
    if not any(group["violations"] for group in stats.values()):
        require(fit["steps"] == 0 and end == proposal["after"]
                and all(r["installed"] == r["proposed"] for r in fit["checks"]),
                "changed an already feasible proposal")
    elif not abstain:
        require(fit["steps"] > 0 and end != proposal["after"], "unresolved conflict")
    return stats


def audit(records):
    it = iter(records)

    def take(stage):
        row = next(it, None)
        require(row and row["stage"] == stage, f"expected {stage}")
        return row

    h = take("start")
    cases = {q["key"]: q for q in h["cases"]}
    order = h["order"]
    conflict = h["schema"] == "flat.conflict.v1"
    require((conflict or h["schema"] == "flat.wake.v1") and h["owner"]["tick"] == 0
            and len(cases) == len(h["cases"]) == len({q["prompt"] for q in cases.values()}) == 16
            and order in ("AB", "BA") and all(
                sum(q["family"] == f and q["split"] == s for q in cases.values()) == 4
                for f in order for s in ("train", "heldout")), "wrong curriculum")
    train = {k for k, q in cases.items() if q["split"] == "train"}
    panels, correct, scores = {}, {}, {}

    def panel(name, tick, entry=None):
        data = take("panel")
        require(data["name"] == name and data["before"] == data["after"]
                and (entry is None or entry == data["before"]) and data["before"]["tick"] == tick
                and set(data["rows"]) == set(cases), "panel mismatch or missing rollback")
        panels[name] = data
        rows = data["rows"]
        exact = correct[name] = {k for k, q in cases.items() if check_rollout(rows[k], q, tick)}
        score = scores[name] = dict(exact=sorted(exact), heldout=sorted(exact-train),
                                    eventless=sum(r["eventless_decisions"] for r in rows.values()))
        if name in ("first", "learned"):
            return
        traces = data["features"]
        require(set(traces) == set(cases), "missing onset")
        distances = {}
        for k, t in traces.items():
            first = rows[k]["full_rank"][0]
            ref = panels["before"]["rows"][k]["full_rank"][0]
            d = t["distance"]
            require((d is not None) == (name != "before" and first["eventful"] and ref["eventful"]),
                    "wrong event mask")
            if not name.startswith("stable"):
                require(first["feature_sha256"] == t["raw"], "unexpected feature transform")
            if d is not None:
                require(all(0 <= d[p] < math.inf for p in
                            ("raw", "deployed", "projected", "before_norm", "after_norm"))
                        and d["projected"] <= d["raw"]+1e-5
                        and (name.startswith("stable") or d["raw"] == d["deployed"] == d["projected"]),
                        "invalid feature distance")
                distances[k] = d
        if name == "before":
            return
        # A first-word margin is a diagnostic even if the free response did not
        # continue to STOP. Count unavailable events instead of imputing a score.
        word = {k: rows[k]["full_rank"][0]["margin"] for k in replay}
        held = [d["deployed"] for k, d in distances.items() if k not in train]
        seen = [d["deployed"] for k, d in distances.items() if k in train]
        score.update(kept=sorted(exact & correct["before"]), gained=sorted(exact-correct["before"]),
                     lost=sorted(correct["before"]-exact), recovered=sorted(exact & forgotten),
                     replay_returned=sorted(exact & forgotten & set(replay)), measured=len(distances),
                     replay_word_margins=word, heldout_measured=len(held), train_measured=len(seen),
                     heldout_deployed=mean(held) if held else None, train_deployed=mean(seen) if seen else None,
                     drift={p: mean(d[p] for d in distances.values()) if distances else None
                            for p in ("raw", "deployed", "projected")})
        if name.endswith("_late"):
            now = correct[name[:-5]]
            previous = scores[name[:-5]]["replay_word_margins"]
            both = [k for k in replay if previous[k] is not None and word[k] is not None]
            changes = [abs(word[k]-previous[k]) for k in both]
            score.update(persisted=sorted(exact & now), returned_and_kept=sorted(exact & now & forgotten),
                         replayed_and_kept=sorted(exact & now & forgotten & set(replay)),
                         newly_lost=sorted(now-exact), paired_word_count=len(both),
                         replay_margin_change=mean(changes) if changes else None)

    for i, family in enumerate(order):
        keys = [k for k in train if cases[k]["family"] == family]
        for j in range(1, 4):
            t = take("train")
            require(t["family"] == family and t["wave"] == j and t["state"]["phase"] == "awake"
                    and t["state"]["tick"] == i*360+j*120 and len(t["items"]) == 12
                    and all(t["items"].count(k) == 3 for k in keys)
                    and t["updates"] + t["eventless"] == 24 and 0 <= t["eventless"] <= 24
                    and t["attempts"] == 12 and t["stored"] == (4 if j == 1 else 0),
                    "training chronology")
        panel(("first", "learned")[i], (i+1)*360)

    samples = []
    for tick, companion in ((720, "learned"), (1520, None), (2320, "before")):
        if tick == 2320:
            panel("before", tick)
        s = take("capture")
        require(s["entry"]["tick"] == tick and set(s["records"]) == train
                and (not companion or s["entry"] == panels[companion]["before"]),
                "invalid calibration bank")
        complete = []
        for k, r in s["records"].items():
            positions = r["positions"]
            require(r["key"] == k and r["split"] == "train" and r["family"] == cases[k]["family"]
                    and [p["target"] for p in positions] == [cases[k]["target"], 50256]
                    and [p["position"] for p in positions] == [0, 1]
                    and r["physical_ticks"] == r["teacher_path_ticks"] + r["scout_discarded_ticks"],
                    "incorrect training pair")
            if companion:
                onset = panels[companion]["rows"][k]["full_rank"][0]
                require(all(onset[f] == positions[0][f] for f in ("eventful", "feature_sha256")),
                        "free and teacher onsets differ")
            if all(p["eventful"] for p in positions):
                complete.append(k)
        require(s["complete"] == complete and (tick != 2320 or set(complete) == train),
                "incomplete pair used for fit")
        samples.append(s)

    if conflict:
        cross = check_protection(take("protection"), "cross", cases, samples[-1]["entry"])
    start = take("entry")
    risks = {}
    for k in train:
        past = [panels["learned"]["rows"][k]]
        if cases[k]["family"] == order[0]:
            past.insert(0, panels["first"]["rows"][k])
        risks[k] = forgetting(past, panels["before"]["rows"][k], 50256)
    forgotten = {k for k, r in risks.items() if r["reason"].startswith("lost_")}
    require(start["risks"] == risks and start["owner"] == samples[-1]["entry"]
            and start["state"]["phase"] == "awake" and start["state"]["tick"] == 2320,
            "priority or entry mismatch")
    window = take("window")
    log, gate = window["observation"], window["gate"]
    replay = check_plan(log, risks, True)
    require(len(replay) == 4 and len(set(replay)) == 4 and window["state"]["tick"] == 2820
            and gate["nrem_ticks"] == 500 and gate["swr_attempt_sample_source"] == "physical_tick"
            and gate["first_joint_gate_ms"] == log["at"]["tick"]-2320
            and gate["adenosine_threshold"] == .35 and gate["swr_ach_max"] == .4
            and window["write"]["episodes_written"] == len(window["write"]["locators"]) == 4,
            "unconfirmed SWR")
    for w, locator in zip(log["writes"], window["write"]["locators"]):
        ep = log["bank"][w["index"]]
        require(locator["pair_id"] == ep["pair_id"] and locator["apical_replay_updates"] == w["updates"]
                and ep["targets"] == [cases[ep["case_id"]]["target"], 50256], "unmatched SWR episode")
    fork = take("fork")
    require(fork["replay"] == replay and fork["owner"]["tick"] == 4319 and fork["from_tick"] == 2820
            and fork["state"]["phase"] == "nrem" and fork["regulation"] == "phase",
            "mismatched NREM fork")
    control = multi = None
    modes = ("native", "single", "multi", "stable")
    checks = {}
    if conflict:
        p = take("preview")
        control = p["sleep"]
        check_sleep(control, 2320, log)
        require(p["fork"] == fork["owner"] and p["change"]["fit"] is None
                and p["change"]["tick"] == control["events"][1]["tick"]
                and p["state"]["tick"] == p["owner"]["tick"] == control["state"]["tick"]+300
                and p["owner"]["projector"] == p["fork"]["projector"]
                and p["state"]["phase"] == "awake", "invalid preview continuation")
        preview = check_protection(take("protection"), "preview", cases, p["owner"])
        require(take("restored")["owner"] == fork["owner"], "preview restoration mismatch")
        modes = ("multi", "guard", "forecast")
    for mode in modes:
        wake = take("wake")
        sleep, end, change = wake["sleep"], wake["end"], wake["change"]
        check_sleep(sleep, 2320, log)
        if mode == "native":
            control = sleep
        require(wake["name"] == mode and wake["fork"] == fork["owner"] and sleep == control
                and sleep["gate_open"] and sleep["write"] == window["write"]
                and change["tick"] == sleep["events"][1]["tick"] == 4320
                and sleep["state"]["tick"] == end["tick"] <= 2320+4096, "unmatched continuation")
        if mode in ("guard", "forecast"):
            extra = {"cross": cross}
            if mode == "forecast":
                extra["preview"] = preview
            checks[mode] = check_guard(change["fit"], proposal, end["projector"], samples, extra)
            shared = [{k: v for k, v in row.items() if k != "installed"}
                      for row in change["fit"]["checks"] if row["source"] != "preview"]
            if mode == "guard":
                guard_rows = shared
            else:
                require(shared == guard_rows, "different evidence on shared constraints")
        else:
            check_fit(mode, change["fit"], wake["fork"]["projector"], end["projector"], samples, replay)
        if mode == "multi":
            multi = end["projector"]
            proposal = change["fit"]
        if mode == "stable":
            require(multi == end["projector"], "projector mismatch in axis comparison")
        panel(mode, end["tick"], end)
        late = take("delay")
        require(late["name"] == mode and late["owner"]["tick"] == late["state"]["tick"] == end["tick"]+600
                and late["state"]["phase"] == "awake" and late["owner"]["projector"] == end["projector"],
                "invalid waking interval")
        panel(mode+"_late", late["owner"]["tick"], late["owner"])

    last = take("complete")
    require(last["source"] == h["source"] and last["restored"] == start["owner"]
            and last["bank"] == start["bank"] and next(it, None) is None,
            "source, bank or final rollback mismatch")
    result = dict(order=order, seed=h["seed"], seconds=last["seconds"], forgotten=sorted(forgotten),
                  replayed=replay, scores=scores)
    if conflict:
        result["checks"] = checks
        for mode in modes:
            both = set(scores[mode+"_late"]["persisted"])
            scores[mode+"_late"].update(prior_retained_both=sorted(correct["before"] & both),
                                        heldout_both=sorted(both-train))
    return result


def load(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return audit(json.loads(line) for line in f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    print(json.dumps(load(parser.parse_args().log), indent=2, allow_nan=False))
