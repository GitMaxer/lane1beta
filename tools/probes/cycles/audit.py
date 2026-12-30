"""Reconstruct the carried trajectory and its per-night controls without PyTorch."""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

from tools.probes.swr.audit import check_plan, check_rollout, check_sleep, require
from tools.probes.swr.priority import forgetting
from tools.probes.wake.audit import check_guard
from .waking import TEN, THREE, decide, verdict
from .adaptive import CONTROLS, SCHEDULE, alternatives, choose, margins


def retain(bank, pairs, owner):
    for key, positions in pairs.items():
        history = bank.setdefault(key, [])
        identity = [p["feature_sha256"] for p in positions]
        if history and identity == [p["feature_sha256"] for p in history[-1][1]]:
            continue
        history.append((owner, positions))
        if len(history) > 3:
            history.pop(1)


def check_memory(info, bank):
    ticks = {k: [r[0]["tick"] for r in v] for k, v in bank.items()}
    require(info["ticks"] == ticks and len(info["digest"]) == 64
            and info["feature_bytes"] == sum(map(len, ticks.values())) * 2 * 516 * 4,
            "wrong physical memory")


def check_update(fit, bank, name, start, end, replay, skip):
    before, after = start["projector"], end["projector"]
    if name == "native" or skip:
        require(fit is None and before == after, "unexpected projector change")
        return
    samples = [dict(complete=[], records={}) for _ in range(3)]
    rescored = set()
    for key, rows in bank.items():
        use = rows[-1:] if name == "recent" else rows
        for i, (owner, positions) in enumerate(use, start=3-len(use)):
            samples[i]["complete"].append(key)
            samples[i]["records"][key] = dict(positions=positions)
            if owner["projector"] != before:
                rescored.add((("first", "middle", "last")[i], key))
    proposal = fit["proposal"]
    counts = {k: sum(k in b["complete"] for b in samples) for k in bank}
    latest = [r for r in fit["checks"] if r["source"] == "last"]
    require(proposal["before"] == before and proposal["axis"] is None
            and proposal["original"] == [r["before"] for r in latest]
            and proposal["installed"] == [r["proposed"] for r in latest]
            and proposal["replay"] == replay and proposal["counts"] == counts
            and proposal["anchors"] == [k for k in bank if k not in replay]
            and proposal["columns"] == sorted({p["target"] for v in bank.values() for p in v[-1][1]})
            and proposal["frozen_before"] == proposal["frozen_after"]
            and math.isclose(proposal["mass"], 2*len(bank)+len(replay))
            and all(r["before"] <= 0 or r["proposed"] >= .5*r["before"] for r in latest)
            and 0 <= proposal["movement"] <= proposal["cap"] + 1e-5
            and 0 < proposal["scale"] <= 1
            and proposal["fraction"] in (1., .5, .25, .125, .0625, .03125, 0.)
            and (proposal["movement"] == 0) == (before == proposal["after"])
            and proposal["skip"] == (None if proposal["movement"] else "no_safe_step"),
            "invalid proposal or replay mass")
    check_guard(fit, proposal, after, samples, {}, rescored=rescored)


def check_waking(day, bank, previous, current, train, new, good, eos, compare):
    """Rebuild the eligibility set and distinguish a preview from a live install."""
    require(day["name"] == "day" and day["before"] == current and day["stop"] == eos,
            "unmatched waking entry")
    check_memory(day["trace"], bank)
    prior = {k: [p["margin"] for p in bank[k][-1][1]] for k in train
             if k not in new and k in bank and bank[k][-1][0] == previous}
    signal = day["signal"]
    require(prior.keys() == signal["prior"].keys() == signal["current"].keys()
            and all(len(signal["prior"][k]) == 2 and
                    all(math.isclose(a, b, abs_tol=2e-6) for a, b in zip(v, signal["prior"][k]))
                    for k, v in prior.items()), "unverified wake anchors")
    expected = decide(signal["prior"], signal["current"], eos,
                      [q["target"] for q in new.values()], [new[k]["target"] for k in good])
    require(signal == expected, "wrong waking trigger or coverage")
    fit, skip, end = day["fit"], signal["skip"], day["end"]
    if skip:
        require(fit is None, "preview despite waking skip")
    else:
        require(fit is not None, "missing waking preview")
        check_update(fit, bank, "day", current, {"projector": fit["after"]}, [], None)
        latest = {(r["key"], r["position"]): r["before"]
                  for r in fit["checks"] if r["source"] == "last"}
        require(all(v == [latest[k, 0], latest[k, 1]] for k, v in signal["current"].items()),
                "waking rescore differs from preview")
        skip = verdict(fit, signal["degraded"], [k for k in eos if k in good])
    paired = bool(compare and not skip and not eos and signal["degraded"])
    require(day["skip"] == skip and day["control"] is paired
            and end["tick"] == current["tick"] and end["outer"] == current["outer"]
            and (end == current if skip else end["projector"] == fit["after"] != current["projector"]),
            "wrong waking install or control")
    return dict(eligible=list(prior), degraded=signal["degraded"], stop=eos,
                missing=signal["missing"], skip=skip, installed=not skip, control=paired)


def check_decision(decision, bank, fork, trace):
    """Reconstruct which training pairs could be retired before seeing any answers."""
    start = fork["owner"]
    fits = decision["fits"]
    require(decision["projector"] == start["projector"] and decision["trace"] == trace
            and {"history", "recent"} <= set(fits), "unbound decision")
    plans = alternatives({k: len(v) for k, v in bank.items()},
                         margins(fits["history"]), margins(fits["recent"]))
    require(decision["plans"] == plans and set(fits) == set(plans) | {"recent"},
            "unexpected retirement scope")
    # Older features have to be rescored at this fork. All copies still start
    # from one projector, even when pruning changes the number of input rows.
    reference = {(r["key"], r["position"], r["feature"]): r["before"]
                 for r in fits["history"]["checks"]}
    choices = {}
    for name, fit in fits.items():
        drop = plans.get(name, {})
        choices[name] = {k: v[drop.get(k, 0):] for k, v in bank.items()}
        check_update(fit, choices[name], name, start, {"projector": fit["after"]},
                     fork["replay"], None)
        require(fit["proposal"]["frozen_before"] == fits["history"]["proposal"]["frozen_before"],
                "inconsistent frozen weights")
        require(all(math.isclose(r["before"], reference[r["key"], r["position"], r["feature"]],
                                 abs_tol=2e-6) for r in fit["checks"]),
                "inconsistent initial margin across candidates")
    selected, outcomes = choose(plans, {m: margins(fits[m]) for m in plans})
    require(decision["selected"] == selected and decision["outcomes"] == outcomes,
            "decision does not follow observed margins")
    return choices[selected]


def check_capture(row, questions, free, owner):
    require(row["entry"] == owner and list(row["records"]) == list(questions), "wrong capture panel")
    complete = {}
    for key, q in questions.items():
        rec = row["records"][key]
        pair = rec["positions"]
        require(rec["key"] == key and rec["split"] == q["split"] == "train"
                and rec["family"] == q["family"] and [p["position"] for p in pair] == [0, 1]
                and [p["target"] for p in pair] == [q["target"], 50256]
                and all(len(p["feature_sha256"]) == 64 for p in pair)
                and rec["physical_ticks"] == rec["teacher_path_ticks"] + rec["scout_discarded_ticks"]
                and rec["teacher_path_ticks"] > 0, "wrong supervised trajectory")
        if key in free:
            onset = free[key]["full_rank"][0]
            require(all(onset[k] == pair[0][k] for k in ("feature_sha256", "eventful", "target")),
                    "wrong teacher onset")
        if all(p["eventful"] for p in pair):
            complete[key] = pair
    require(row["complete"] == list(complete), "incomplete pair admitted")
    return complete


def check_shared(shared, first, new, prompts):
    nouns = {}
    for i in (0, 1):
        nouns[i], = {q["prompt"].split()[i+1] for q in first if q["pair"].endswith(f"-{i}")}
    expected = []
    for q in new.values():
        idx = int(q["pair"][-1])
        words = q["prompt"].split()
        words[idx+1] = nouns[1-idx]
        expected.append(dict(q, key=q["key"]+"-shared", pair=q["pair"]+"-shared",
                             prompt=" ".join(words), contrast="shared"))
    require(shared == expected and not any(q["prompt"] in prompts for q in shared),
            "unassigned shared context")
    prompts.update(q["prompt"] for q in shared)
    return {q["key"]: q for q in shared}


def audit(records):
    return _audit(records, interrupted=False)


def interrupted_run(records):
    """Audit the recorded prefix only, never issue a third or delayed score."""
    return _audit(records, interrupted=True)


def follow_recoveries(cycles, late):
    """Track previously lost training answers without credit for a later relearning."""
    surviving = set(late)
    following = None
    for cycle in reversed(cycles):
        awake = set(cycle["adaptive"])
        restored = awake.intersection(cycle["lost_before_sleep"])
        cycle["restored"] = sorted(restored)
        # A fresh lesson or a daytime correction can intervene before the next panel.
        cycle["next_pre"] = (sorted(restored.intersection(following["pre"]))
                             if following is not None else None)
        cycle["unbroken_wakes_and_delay"] = sorted(restored & surviving)
        surviving &= awake
        following = cycle


def check_drift(previous, family, decision, pre):
    """Compare old wake inputs with new free behavior, without mixing their features."""
    prior = {k: row["full_rank"] for k, row in previous.items()
             if row["family"] != family and row["exact_eos"]
             and all(r["margin"] > 0 for r in row["full_rank"])}
    checks = decision["fits"]["history"]["checks"] if decision else []
    gaps = {(r["key"], r["position"], r["feature"]): r["before"] for r in checks}
    scored, failed = [], []
    for k, pair in prior.items():
        now = [gaps.get((k, i, p["feature_sha256"])) for i, p in enumerate(pair)]
        if None not in now:
            scored.append(k)
            if min(now) <= 0:
                failed.append(k)
    return dict(eligible=sorted(prior), scored=sorted(scored), predicted=sorted(failed),
                lost=sorted(set(scored)-pre))


def _audit(records, *, interrupted):
    stream = iter(records)

    def take(stage):
        r = next(stream, None)
        require(r and r["stage"] == stage, f"expected {stage}")
        return r

    header = take("start")
    order, carry = header["order"], header["owner"]
    cases = {q["key"]: q for q in header["cases"]}
    prompts = {q["prompt"] for q in cases.values()}
    legacy = header["schema"] == "flat.cycles.v1"
    guarding = header["schema"] in (TEN, THREE)
    if guarding:
        require(type(header.get("compare_wake")) is bool, "missing control policy")
    adaptive = header["schema"] in (TEN, "flat.reconsolidation.v1", "flat.reconsolidation.off.v1")
    daytime = guarding or header["schema"] in (
        "flat.reconsolidation.v1", "flat.cycles.day.v2", "flat.cycles.day.v3")
    valid = (header["schema"] in ("flat.cycles.v1", "flat.cycles.day.v2") if interrupted else
             header["schema"] in (THREE, "flat.cycles.v3", "flat.cycles.day.v3"))
    families = 4 if adaptive else 3
    protocol = (not interrupted and order == SCHEDULE) if adaptive else (valid and sorted(order) == list("ABC"))
    require(protocol and carry["tick"] == 0
            and len(cases) == len(header["cases"]) == len(prompts) == families*8
            and len({q["target"] for q in cases.values()}) == families*2 and all(
                sum(q["family"] == f and q["split"] == s for q in cases.values()) == 4
                for f in order for s in ("train", "heldout")), "invalid curriculum")
    bank, past, seen, train, episodes = {}, {}, {}, {}, {}
    cycles, interleaved = [], 0
    prior, last_train = set(), {}

    def panel(name, keys, tick, entry=None, observe=False):
        p = take("protection" if observe else "panel")
        owner, rows = p["before"], p["rows"]
        require(p["name"] == name and owner == p["after"] and owner["tick"] == tick
                and (entry is None or entry == owner) and list(rows) == list(keys),
                "unmatched evaluation panel")
        correct = {k for k in keys if check_rollout(rows[k], cases[k], tick)}
        if not observe:
            return correct
        valid = {k: rows[k]["full_rank"] for k in keys if k in correct and
                 all(r["margin"] > 0 for r in rows[k]["full_rank"])}
        require(p["cases"] == [cases[k] for k in keys] and p["admitted"] == list(valid),
                "unverified free memory")
        return correct, rows, valid, owner

    for i, family in enumerate(order):
        lesson = take("lesson")
        require(lesson["entry"] == carry and lesson["family"] == family, "broken wake continuity")
        fresh = {k: q for k, q in cases.items() if q["family"] == family}
        new = {k: q for k, q in fresh.items() if q["split"] == "train"}
        novel = family not in order[:i]
        train.update(new)
        seen.update(fresh)
        hold = [k for k in seen if k not in train]
        require(novel or not lesson["shared"], "extra shared inputs on review")
        aug = check_shared(lesson["shared"], list(train.values())[:4], new, prompts) if novel else {}
        tick = carry["tick"]
        baseline = panel("baseline", fresh, tick, carry) if novel else set()
        for wave in range(1, 4):
            t = take("train")
            tick += 120
            require(t["family"] == family and t["wave"] == wave and t["state"]["tick"] == tick
                    and t["state"]["phase"] == "awake" and len(t["items"]) == 12
                    and all(t["items"].count(k) == 3 for k in new)
                    and t["attempts"] == 12 and t["stored"] == (4 if novel and wave == 1 else 0)
                    and t["updates"] + t["eventless"] == 24 and 0 <= t["eventless"] <= 24,
                    "invalid training dose")
        learned, rows, good, current = panel("acquired", new, tick, observe=True)
        errors = {k: q for k, q in new.items() if k not in good}
        if errors:
            good.update(check_capture(take("capture"), errors, rows, current))
        retain(bank, good, current)
        for k in new:
            past.setdefault(k, []).append(rows[k])
        waking = None
        if daytime:
            day = take("day")
            eos = [k for k in new if rows[k]["decision_ids"] == [50256]]
            if guarding:
                waking = check_waking(day, bank, carry, current, train, new, good, eos,
                                      header["compare_wake"])
            else:
                covered = {q["target"] for k, q in new.items() if k in bank}
                skip = ("no_early_stop" if not eos else
                        "missing_target" if covered != {q["target"] for q in new.values()} else None)
                require(day["name"] == "day" and day["before"] == current and day["stop"] == eos
                        and day["skip"] == skip and day["end"]["tick"] == tick
                        and day["end"]["outer"] == current["outer"]
                        and (not skip or day["end"] == current), "wrong waking intervention")
                check_memory(day["trace"], bank)
                check_update(day["fit"], bank, "day", current, day["end"], [], skip)
        projector = (day["end"] if daytime else current)["projector"]
        samples = take("rest")["samples"]
        require(1 <= len(samples) <= 32 and all(
            s["phase"] == "awake" and s["tick"] == tick+100*(j+1) for j, s in enumerate(samples))
            and all(s["ado"] < .39 for s in samples[:-1])
            and (len(samples) == 32 or samples[-1]["ado"] >= .39), "wrong waking dose")
        tick = samples[-1]["tick"]
        paired = guarding and waking["control"]
        if paired:
            receipt = take("wake_control")
            untreated = receipt["end"]
            require(receipt["fork"] == day["before"] and receipt["samples"] == samples
                    and untreated["tick"] == tick
                    and untreated["projector"] == day["before"]["projector"],
                    "unmatched waking control")
            control_set = panel("untreated", seen, tick, untreated)
        pre, rows, good, current = panel("pre", train, tick, observe=True)
        require(current["projector"] == projector, "unlogged waking fit")
        compare = i+1 in CONTROLS if adaptive else True
        if compare or paired:
            pre |= panel("pre_hold", hold, tick, current)
        if paired:
            require(receipt["protected"] == current, "wrong carried waking branch")
            waking.update(untreated=sorted(control_set), gained=sorted(pre-control_set),
                          lost=sorted(control_set-pre))
        if guarding:
            waking.update(old_pre=sorted(pre & (train.keys()-new.keys())),
                          current_pre=sorted(pre & new.keys()), heldout_pre=sorted(pre & set(hold)),
                          old_count=len(train)-len(new), current_count=len(new),
                          heldout_count=len(hold) if compare or paired else 0)
        risk = {k: forgetting(past[k], rows[k], 50256) for k in train}
        refresh = {k: q for k, q in train.items() if k not in good}
        good.update(check_capture(take("capture"), {**refresh, **aug}, rows, current))
        retain(bank, good, current)
        entry = take("entry")
        require(entry["owner"] == current and entry["state"] == samples[-1] and entry["risks"] == risk,
                "entry or forgetting history mismatch")
        check_memory(entry["trace"], bank)
        window = take("window")
        obs = window["observation"]
        ages = [i-order.index(train[r["case_id"]]["family"]) for r in obs["bank"]]
        require(entry["epochs"] == ages and entry["interleaved_replays"] == interleaved
                and all(r["targets"] == [train[r["case_id"]]["target"], 50256]
                        and r == episodes.get(r["case_id"], r) for r in obs["bank"]),
                "altered episode or age")
        episodes.update({r["case_id"]: r for r in obs["bank"]})
        replay = check_plan(obs, risk, True, epochs=ages, interleaved_replays=interleaved)
        if obs["plan"] and obs["plan"]["interleaved"]:
            interleaved += 1
        fork = take("fork")
        missing = [k for k in train if k not in bank]
        skip = "incomplete_swr" if len(replay) != 4 else "missing_training_trace" if missing else None
        require(fork["replay"] == replay and fork["skip"] == skip and fork["missing"] == missing
                and fork["regulation"] == "phase" and fork["from_tick"] == window["state"]["tick"] == tick+500
                and window["state"]["phase"] == "nrem" and fork["owner"]["tick"] == tick+1999
                and fork["owner"]["projector"] == current["projector"], "unmatched fork")
        if not legacy:
            state = fork["state"]
            policy = "phase" if state["atp"] >= .8 else ("calcium" if interrupted else "attenuate")
            require(state["tick"] == fork["owner"]["tick"] and state["phase"] == "nrem"
                    and fork["threshold"] == .8 and 0 <= state["atp"] <= 1
                    and fork["recovery"] == policy, "unmatched recovery policy")
        if adaptive:
            require(window["gate"]["nrem_ticks"] == 1999, "incomplete SWR observation")
        if interrupted and i == 2:
            if not legacy:
                failure = take("failure")
                require(failure["name"] == "native" and failure["state"]["tick"] == tick+4096
                        and failure["state"]["phase"] == "nrem"
                        and failure["reason"] == "missing REM boundary", "invalid termination")
            require(next(stream, None) is None, "unexpected continuation in interrupted log")
            return dict(order=order, cycles=cycles, complete=False, pre=sorted(pre),
                        replay=replay, acquired=sorted(learned), baseline=sorted(baseline))
        control = decision = None
        scores = {}
        selected_bank = bank
        modes = ["native", "recent", "history"] if i == 2 else ["native", "history"]
        if adaptive:
            modes = ["history", "recent", "adaptive"] if compare else ["adaptive"]
            if not skip:
                decision = take("decision")
                selected_bank = check_decision(decision, bank, fork, entry["trace"])
        for mode in modes:
            wake = next(stream, None)
            while wake and wake["stage"] == "retry":
                require(not interrupted and mode == modes[0] and wake["name"] == mode
                        and (policy == "attenuate" or adaptive and policy == "phase")
                        and wake["recovery"]["mode"] == policy and wake["state"]["tick"] == tick+4096
                        and wake["state"]["phase"] != "awake"
                        and wake["reason"] in ("missing REM boundary", "incomplete sleep bout"),
                        "unjustified recovery retry")
                policy = "attenuate" if policy == "phase" else "inhibit"
                wake = next(stream, None)
            require(wake and wake["stage"] == "wake", "expected wake")
            end, sleep = wake["end"], wake["sleep"]
            if not interrupted:
                r = sleep["recovery"]
                elapsed = end["tick"] - fork["owner"]["tick"]
                require(r["mode"] == policy and r["bypass"] >= 1
                        and (r["changed"] == 0 if policy == "phase" else r["changed"] > 0)
                        and r["bypass"] + r["changed"] == elapsed
                        and [s["tick"] for s in r["observations"]] ==
                        list(range(fork["owner"]["tick"]+200, end["tick"]+1, 200)),
                        "unmatched recovery dose")
            check_sleep(sleep, tick, obs)
            require(wake["name"] == mode and wake["fork"] == fork["owner"]
                    and wake["change"]["tick"] == sleep["events"][1]["tick"]
                    and sleep["write"] == window["write"]
                    and sleep["gate_open"] == bool(obs["plan"])
                    and sleep["gate"]["first_joint_gate_ms"] == window["gate"]["first_joint_gate_ms"]
                    and (control is None or control == sleep)
                    and end["tick"] == sleep["state"]["tick"] <= tick + 4096,
                    "unmatched sleep control")
            fit = wake["change"]["fit"]
            if decision:
                expected = decision["selected"] if mode == "adaptive" else mode
                require(fit == decision["fits"][expected] and fit["after"] == end["projector"],
                        "installed fit not selected by the training comparison")
            else:
                check_update(fit, bank, mode, fork["owner"], end, replay, skip)
            control = sleep
            if mode != modes[-1]:
                scores[mode] = sorted(panel(mode, seen, end["tick"], end))
        carry = end
        if decision and not fit["skip"]:
            bank = selected_bank
        correct, awake, good, current = panel(modes[-1], train, end["tick"], end, observe=True)
        correct |= panel(modes[-1]+"_hold", hold, end["tick"], end)
        retain(bank, good, current)
        for k in train:
            past[k].extend([rows[k], awake[k]])
        saved = take("carry")
        require(saved["owner"] == carry, "wake state changed")
        check_memory(saved["trace"], bank)
        forgotten = {k for k in train if risk[k]["reason"].startswith("lost_")}
        lost = forgotten.intersection(replay)
        scores[modes[-1]] = sorted(correct)
        if guarding:
            scores["waking"] = waking
        if adaptive:
            scores.update(novel=novel, pre_count=len(seen if compare or paired else train),
                          lost_before_sleep=sorted(forgotten),
                          drift=check_drift(last_train, family, decision, pre),
                          selected=decision["selected"] if decision else None,
                          retired=decision["plans"][decision["selected"]] if decision and not fit["skip"] else {})
            last_train = awake
        cycles.append(dict(family=family, baseline=sorted(baseline), acquired=sorted(learned),
                           pre=sorted(pre), replay=replay, lost_replayed=sorted(lost),
                           restored_replayed=sorted(correct & lost),
                           retained=sorted(prior & correct), lost=sorted(prior-correct),
                           new=sorted(correct & fresh.keys()) if novel else [], **scores))
        prior = correct

    delay = take("delay")
    end = delay["owner"]
    require(end["tick"] == delay["state"]["tick"] == carry["tick"]+600
            and delay["state"]["phase"] == "awake" and end["projector"] == carry["projector"],
            "unmatched delayed wake")
    late = panel("late", seen, end["tick"], end)
    done = take("complete")
    require(done["source"] == header["source"] and done["restored"] == header["owner"]
            and next(stream, None) is None, "invalid source or final rollback")
    if adaptive:
        follow_recoveries(cycles, late)
    return dict(order=order, daytime=daytime, seed=header["seed"], seconds=done["seconds"], cycles=cycles,
                late=sorted(late), retained_late=sorted(prior & late), lost_late=sorted(prior-late))


def load(path):
    def records():
        files = sorted(path.glob("night-*.jsonl.gz")) if path.is_dir() else [path]
        for file in files:
            opener = gzip.open if file.suffix == ".gz" else open
            with opener(file, "rt", encoding="utf-8") as f:
                yield from map(json.loads, f)

    return audit(records())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    print(json.dumps(load(parser.parse_args().log), indent=2, allow_nan=False))
