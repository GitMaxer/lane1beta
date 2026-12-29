"""Standard-library audit of a complete sleep experiment, including the wake controls."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
from statistics import mean

from .audit import classify, color_contrasts, lesson_plan, require, verify_decisions

MODES = ("native", "axis", "replay", "joint")
AFTER = (*MODES, "quiet", "quiet_joint")


def flat(owner):
    return {k: owner[k] for k in ("state", "clock", "projector")}


def check_memory(bank, groups):
    repeats = min(map(len, groups.values()), default=0)
    require(repeats >= 2 and bank["repeats"] == repeats and len(groups) == 16,
            "missing balanced awake observations")
    selected = [rec for rows in groups.values() for rec in rows[-repeats:]]
    require(bank["read_count"] == sum(map(len, groups.values()))
            and bank["selected"] == [t for t, _ in selected]
            and bank["targets"] == [y for _, y in selected],
            "replay selection differs from the training chronology")
    require(0 < bank["within_variance_fraction"] <= 1.000001
            and 0 <= bank["centroid_leak_max"] <= 1e-5, "invalid estimated drift")


def check_calibration(row, cases, before):
    train = [c for c in cases.values() if c["split"] == "train"]
    require(flat(row["owner"]) == before["owner"] and len(row["records"]) == len(train) == 8,
            "wrong calibration owner or count")
    count = 0
    for case, record in zip(train, row["records"]):
        key = case["key"]
        positions = record["positions"]
        require(record["key"] == key and record["split"] == "train" and len(positions) == 2
                and record["family"] == case["family"]
                and record["physical_ticks"] == record["teacher_path_ticks"] + record["scout_discarded_ticks"]
                and positions[0]["feature_sha256"] == before["rows"][key]["raw"]
                and positions[0]["eventful"] == before["rows"][key]["event"],
                "heldout or mismatched calibration onset")
        for i, sample in enumerate(positions):
            require(sample["position"] == i and sample["target"] == (50256 if i else case["target"]),
                    "wrong calibration target")
            if sample["eventful"]:
                require(0 <= sample["native_linear_max_abs_error"] <= 1e-3
                        and 1 <= sample["rank"] <= 50257, "invalid native calibration score")
                count += 1
    require(count == row["count"] > 0, "missing eventful calibration reads")
    return count


def check_installed(fit, bank):
    data = fit["installed"]
    pin = data["unsupported_before"]
    count = bank["repeats"] * (16 + bank["anchor_count"])
    require(len(pin) == 64 and pin == data["unsupported_after"]
            and len(data["strongest_unsupported"]) == len(data["margin_vs_unsupported"]) == count
            and all(type(t) is int and 0 <= t < 50257 and t not in fit["active"]
                    for t in data["strongest_unsupported"])
            and all(math.isfinite(x) for x in data["margin_vs_unsupported"])
            and math.isclose(data["movement"], fit["applied_norm"], abs_tol=1e-5)
            and 0 <= data["nll"] <= data["loss"] < math.inf
            and math.isclose(data["loss"], data["nll"] + .05 * data["movement"]**2),
            "invalid installed FP32 fit")
    if bank["anchor_count"]:
        guard = fit["calibration"]
        old, new = guard["margins_before"], guard["margins_after"]
        slack = [b - .5*a for a, b in zip(old, new) if a > 0]
        require(len(old) == len(new) == bank["anchor_count"]
                and all(math.isfinite(v) for v in old+new)
                and len(slack) == guard["protected"] and min(slack) >= 0
                and math.isclose(min(slack), guard["min_slack"], rel_tol=1e-5, abs_tol=1e-6)
                and fit["scale"] <= guard["fraction"], "calibration margin violation")


def check_boundary(sample, tick, phase, flags):
    require(sample["tick"] == tick and sample["phase"] == phase
            and sample["flags"] == flags and all(flags[k] is True for k in ("core", "life", "loop", "writer"))
            and type(flags["training_active"]) is bool and flags["hippocampal_override"] is None
            and all(0 <= sample[k] < math.inf for k in ("atp", "ado", "ach", "load"))
            and 0 <= sample["load_source"] <= tick, "mismatched physiology or learning flags")


def check_bout(row, split):
    start, end = split["baseline"], row["observed"]
    change, sleep = row["change"], row["sleep"]
    flags = start["flags"]
    check_boundary(start, split["awake"]["clock"], "awake", flags)
    check_boundary(split["observed"], split["fork"]["clock"], "nrem", flags)
    check_boundary(change["boundary"], change["tick"], "rem", flags)
    check_boundary(end, row["owner"]["clock"], "awake", flags)
    tagged = sleep["tagged"]
    locators = tagged.get("locators", [])
    require(end["events"] == sleep["replay_events"] and end["matches"] == sleep["replay_synapses"]
            and end["events"] - start["events"] == sleep["bout_events"] == tagged["events"]
            and end["matches"] - start["matches"] == sleep["bout_matches"] == tagged["matching_synapses"]
            and len(locators) + tagged.get("locator_omitted", 0) == tagged["events"]
            and sum(tagged.get("locator_status_counts", {}).values()) == tagged["events"]
            and 0 <= tagged["applied_transfer_l1"] < math.inf, "inconsistent tagged replay")
    if not tagged.get("locator_omitted"):
        for k in ("matching_synapses", "requested_transfer_l1", "applied_transfer_l1"):
            require(math.isclose(sum(l[k] for l in locators), tagged[k]), "wrong replay locator totals")


def check_change(change, mode, bank, entry, end):
    axis, replay = mode in ("axis", "joint"), mode in ("replay", "joint")
    require(change["mode"] == mode and change["axis"] is axis
            and change["axis_sha256"] == (bank["axis_sha256"] if axis else None)
            and change["before"] == entry and change["after"] == end,
            "incorrect intervention or projector identity")
    fit = change["fit"]
    if not replay:
        require(fit is None and entry == end, "unexpected replay write")
        return
    active = sorted(set(bank["targets"]))
    calibration = (fit or {}).get("calibration")
    skipped = False
    if bank.get("anchor_count"):
        require(calibration and calibration["fraction"] in (1., .5, .25, .125, .0625, .03125, 0.)
                and math.isfinite(calibration["min_slack"]) and calibration["min_slack"] >= 0
                and 0 < calibration["protected"] <= bank["anchor_count"]
                and fit["fit_observations"] == bank["repeats"] * (16 + bank["anchor_count"]),
                "missing calibration guard")
        skipped = calibration["fraction"] == 0
    else:
        require(not calibration, "undeclared calibration")

    require(fit and fit["active"] == active and fit["all_columns_present"] == 50257
            and fit["unsupported_columns_preserved"] == 50257-len(active)
            and fit["ridge"] == .1 and fit["max_iter"] == 40
            and 0 <= fit["scale"] <= 1 and 0 <= fit["applied_norm"] <= fit["cap"] + 1e-5
            and (fit["scale"] == 0) == (fit["applied_norm"] == 0) == skipped
            and math.isfinite(fit["loss_before"]) and 0 <= fit["loss_after"] <= fit["loss_before"] + 1e-9
            and (entry == end) == skipped, "unbounded or missing replay fit")
    if bank.get("v2"):
        check_installed(fit, bank)


def check_wake(row, mode, split, bank):
    fork, awake = split["fork"], split["awake"]
    start, end = awake["clock"], row["owner"]["clock"]
    require(row["fork"] == fork and row["label"] == mode and end == start + row["ticks"]
            and row["ticks"] <= split["budget"], "unmatched sleep boundary")
    events = row["events"]
    require([(r["from"], r["to"]) for r in events] ==
            [("awake", "nrem"), ("nrem", "rem"), ("rem", "awake")], "incomplete sleep phases")
    change = row["change"]
    require(events[0]["tick"] == start and events[0]["provenance"] == "requested"
            and events[1]["tick"] == change["tick"] > fork["clock"]
            and events[2]["tick"] == end
            and events[1]["time_ms"] - events[0]["time_ms"] >= split["nrem_min_ms"]
            and events[2]["time_ms"] - events[1]["time_ms"] >= split["rem_duration_ms"],
            "wrong transition clock")
    sleep = row["sleep"]
    gate = sleep["gate"]
    require(sleep["nrem_ticks"] == gate["nrem_ticks"] == change["tick"]-start-1
            and 0 <= gate["joint_gate_ticks"] <= gate["nrem_ticks"]
            and (gate["swr_attempted"] or sleep["swr_skipped_reason"])
            and sleep["sws"]["edges_sprouted"] == 0
            and sleep["homeostasis"]["downscale_factor"] == .992,
            "missing native sleep or gating evidence")
    check_change(change, mode, bank, fork["projector"], row["owner"]["projector"])
    if bank["v2"]:
        check_bout(row, split)


def paired_outcomes(panels, wakes, ordinary):
    """Report differences by item. Never infer a pair from a frozen or missing control."""
    result = {}
    for mode, awake in (("native", "ordinary"), ("joint", "ordinary_joint")):
        x, y = wakes[mode]["change"], ordinary[awake]["change"]
        matched = all(x[k] == y[k] for k in ("tick", "mode", "axis_sha256", "before", "after"))
        first, second = panels[mode]["rows"], panels[awake]["rows"]
        sleep_ok = {k for k, v in first.items() if v["status"] == "exact"}
        awake_ok = {k for k, v in second.items() if v["status"] == "exact"}
        result[mode] = dict(awake_control=awake, same_intervention=matched,
                            correct_both=sorted(sleep_ok & awake_ok),
                            correct_sleep_only=sorted(sleep_ok - awake_ok),
                            correct_awake_only=sorted(awake_ok - sleep_ok),
                            changed_text=sorted(k for k in first if first[k]["answer"] != second[k]["answer"]),
                            same_raw_onsets=sum(first[k]["raw"] == second[k]["raw"] for k in first))
    return result


def audit(records):
    stream = iter(records)

    def take(stage):
        row = next(stream, None)
        require(row and row["stage"] == stage, f"expected {stage}")
        return row

    start = take("start")
    order = start["order"]
    v2 = start["schema"] == "flat.sleep.v2"
    require((v2 or start["schema"] == "flat.sleep.v1") and order in ("AB", "BA")
            and start["policy"] == "compensated" and tuple(start["modes"]) == MODES
            and start["owner"]["clock"] == 0, "wrong protocol")
    cases = {c["key"]: c for c in start["cases"]}
    transfer = start["transfer"]
    require(len(cases) == len(transfer) == 16 and
            len({c["prompt"] for c in start["cases"] + transfer}) == 32
            and Counter((c["family"], c["split"]) for c in cases.values()) ==
            Counter({(f, s): 4 for f in "AB" for s in ("train", "heldout")}),
            "invalid train or transfer panel")
    for c in transfer:
        variant, base = c["key"].split("-", 1)
        require(variant == c["contrast"] and variant in ("swapped", "novel")
                and cases[base]["split"] == c["split"] == "heldout"
                and c["pair"] == variant + "-" + cases[base]["pair"]
                and all(c[k] == cases[base][k] for k in ("color", "target", "family")),
                "invalid wording transfer")
    panels, waves, wakes = {}, [], {}
    groups = {(c["key"], slot): [] for c in cases.values() if c["split"] == "train"
              for slot in (0, 1)}

    after = list(AFTER)
    def panel(label, clock, expected=None):
        items = transfer if label.endswith("_transfer") else list(cases.values())
        measured = {}
        for case in items:
            key = case["key"]
            event = take("free")
            require(event["label"] == label and key not in measured, "out-of-order generation")
            row = event["row"]
            verify_decisions(row, clock)
            status = classify(row, case, 50256)
            score = row["full_rank"][0]
            use_axis = label in ("axis", "joint", "quiet_joint", "joint_transfer", "ordinary_joint")
            if not use_axis:
                require(event["raw_sha256"] == score["feature_sha256"], "unexpected feature transform")
            paired = label in after and score["eventful"] and panels["before"]["rows"][key]["event"]
            dist = event["distance"]
            require((dist is not None) == bool(paired), "missing or fabricated drift measurement")
            if paired:
                require(set(dist) == {"raw", "deployed", "projected"}
                        and all(math.isfinite(x) and x >= 0 for x in dist.values())
                        and dist["projected"] <= dist["raw"] + 1e-5
                        and (use_axis or dist["deployed"] == dist["projected"] == dist["raw"]),
                        "invalid feature distance")
            decisions = row["decision_ids"]
            wrong_prefix_eos = (len(decisions) >= 2 and decisions[-1] == 50256
                                and decisions[:-1] != [case["target"]])
            # Only compare the stop margin following a correct first token.
            measured[key] = dict(status=status, answer=row["observed_output"], event=score["eventful"],
                                 wrong_prefix_eos=wrong_prefix_eos, onset_margin=score["margin"],
                                 stop_margin=(row["full_rank"][1]["margin"]
                                              if decisions[:1] == [case["target"]] else None),
                                 ticks=row["physical_ticks"], distance=dist, raw=event["raw_sha256"])
        state = take("restore")
        require(state["before"] == state["after"] and state["label"] == label
                and state["count"] == 16 and state["after"]["clock"] == clock
                and (expected is None or flat(expected) == state["after"]), "unrestored panel")
        correct = {k for k, v in measured.items() if v["status"] == "exact"}
        families = {}
        for f in "AB":
            keys = [c["key"] for c in items if c["family"] == f]
            exact = [k for k in keys if k in correct]
            held = [c["key"] for c in items if c["key"] in exact and c["split"] == "heldout"]
            families[f] = dict(exact=exact, heldout=held)
            if label in after:
                prior = set(panels["before"]["families"][f]["exact"])
                families[f].update(retained=sorted(prior & correct), gained=sorted(set(exact) - prior),
                                   lost=sorted(prior - correct))
        panels[label] = dict(rows=measured, owner=state["after"], families=families,
                             wrong_prefix_eos=sum(v["wrong_prefix_eos"] for v in measured.values()),
                             contrasts=color_contrasts(items, measured),
                             outcomes=dict(Counter(r["status"] for r in measured.values())))

    clock = 0
    for i, family in enumerate(order):
        if i:
            guard = take("protection")
            require(guard["policy"] == "compensated" and guard["margin_fraction"] == .5
                    and guard["observations"] == sum(w["updated"] for w in waves), "wrong awake guard")
        for wave in range(1, 4-i):
            item = take("train")
            plan = lesson_plan(cases, family, wave)
            credits = item["credits"]
            require(item["family"] == family and item["wave"] == wave and item["schedule"] == plan
                    and item["wave_idx"] == len(waves)+1 and item["ticks"] == 120
                    and item["awake"] and len(credits) == 24
                    and sum(c["updated"] for c in credits) == item["updated"]
                    and sum(not c["eventful"] for c in credits) == item["eventless"],
                    "incorrect physical training dose")
            if i:
                require(item["frozen_sha256"] and (wave == 1 or item["frozen_sha256"] ==
                        waves[-1]["frozen_sha256"]), "frozen writer mismatch")
            prev = clock
            for j, c in enumerate(credits):
                key, pos = plan[j//2], j % 2
                t = c["frames"]
                require(c["target"] == (50256 if pos else cases[key]["target"])
                        and t and prev < t[0] and t == sorted(set(t)) and t[-1] <= clock+120,
                        "training target or frames changed")
                prev = t[-1]
                if c["eventful"] and c["updated"]:
                    require(len(c["read_sha256"]) == 64, "unbound decoder read")
                    groups[key, pos].append((prev, c["target"]))
                else:
                    require("read_sha256" not in c, "eventless replay admission")
            waves.append(item)
            clock += 120
        panel("first" if i == 0 else "before", clock)
    calibration = take("calibration") if start.get("calibrate") else None
    bank = take("memory")
    bank = dict(bank, v2=v2, anchor_count=check_calibration(calibration, cases, panels["before"])
                if calibration else 0)
    check_memory(bank, groups)
    split = take("nrem")
    require(flat(split["awake"]) == panels["before"]["owner"]
            and split["fork"]["clock"] == clock + split["prefix"]
            and split["prefix"] + 1 == split["nrem_min_ms"] == 2000
            and split["rem_duration_ms"] == 1000, "wrong sleep prefix")
    if calibration:
        require(split["awake"] == calibration["owner"], "calibration mutated the outer runtime")
    for mode in MODES:
        wake = take("wake")
        check_wake(wake, mode, split, bank)
        wakes[mode] = wake
        require(wake["ticks"] == wakes["native"]["ticks"], "unequal durations")
        panel(mode, clock+wake["ticks"], wake["owner"])
        if mode in ("native", "joint"):
            panel(mode+"_transfer", clock+wake["ticks"], wake["owner"])

    duration = wakes["native"]["ticks"]
    abstain = None
    ordinary = {}
    if v2:
        at = wakes["native"]["change"]["tick"]
        flags = split["baseline"]["flags"]
        require(all(w["change"]["tick"] == at for w in wakes.values()), "different update clocks")
        for label in ("prefix", "ordinary", "ordinary_joint"):
            record = next(stream, None)
            require(record is not None, "missing ordinary control")
            observed = record["observed"]
            if record["stage"] == "abstain":
                require(record["label"] == label and 0 <= record["ticks"] <= duration
                        and observed["tick"] == clock + record["ticks"]
                        and (observed["phase"] != "awake" or observed["flags"] != flags),
                        "unjustified abstention")
                abstain = record
                break
            if label == "prefix":
                fork = record["fork"]
                require(record["stage"] == "ordinary_fork" and record["entry"] == split["awake"]
                        and fork["clock"] == at-1, "wrong ordinary fork")
                check_boundary(observed, at-1, "awake", flags)
                continue
            change, owner = record["change"], record["owner"]
            require(record["stage"] == "ordinary" and record["label"] == label
                    and record["fork"] == fork and owner["clock"] == clock+duration
                    and record["ticks"] == duration and change["tick"] == at, "unmatched ordinary clock")
            check_boundary(change["boundary"], at, "awake", flags)
            check_boundary(observed, clock+duration, "awake", flags)
            mode = "native" if label == "ordinary" else "joint"
            check_change(change, mode, bank, fork["projector"], owner["projector"])
            ordinary[label] = record
            after.append(label)
            panel(label, clock+duration, owner)

    quiet = take("quiet")
    require(quiet["entry"] == split["awake"] and quiet["owner"]["clock"] == clock+duration
            and quiet["clocks"] == list(range(clock+1, clock+duration+1))
            and quiet["ticks"] == duration and quiet["phase"] == "awake"
            and quiet["before"] == quiet["after"]
            and quiet["before"][1] == quiet["owner"]["projector"] == split["awake"]["projector"],
            "unmatched zero-input control")
    panel("quiet", clock+duration, quiet["owner"])
    applied = take("awake_apply")
    require(applied["entry"] == quiet["owner"], "wrong awake owner")
    check_change(applied["change"], "joint", bank, quiet["owner"]["projector"],
                 applied["owner"]["projector"])
    panel("quiet_joint", clock+duration, applied["owner"])
    end = take("complete")
    require(end["restored"] == split["awake"] and end["source"] == start["source"]
            and next(stream, None) is None, "invalid final rollback or trailing records")
    common = [k for k in cases if all(panels[m]["rows"][k]["distance"] for m in after)]
    for mode in after:
        p = panels[mode]
        p["distance"] = {k: mean(p["rows"][key]["distance"][k] for key in common)
                         if common else None for k in ("raw", "deployed", "projected")}
        p["screen"] = (len(panels["first"]["families"][order[0]]["exact"]) == 8
                       and all(len(f["exact"]) >= 6 and len(f["heldout"]) >= 3
                               for f in p["families"].values()))
    return dict(order=order, seed=start["seed"], source=start["source"], panels=panels,
                schema=start["schema"], ordinary=ordinary, abstain=abstain,
                matched_awake_complete=v2 and abstain is None,
                paired=paired_outcomes(panels, wakes, ordinary) if v2 and abstain is None else None,
                common_eventful=common, memory=bank, sleep=wakes, duration=duration,
                calibration_ticks=sum(r["physical_ticks"] for r in calibration["records"])
                if calibration else 0,
                training_ticks=clock, free_ticks=sum(r["ticks"] for p in panels.values()
                                                    for r in p["rows"].values()),
                seconds=end["elapsed"], release_permitted=False)


def load(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return audit(json.loads(line) for line in f)


def table(summary):
    lines = ["| Condition | A /8 | Held A /4 | B /8 | Held B /4 | Both colors /8 | Silent onset | Immediate EOS |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, p in summary["panels"].items():
        if name.endswith("_transfer"):
            continue
        scores = [len(p["families"][f][k]) for f in "AB" for k in ("exact", "heldout")]
        counts = p["outcomes"]
        cells = [name, *scores, len(p["contrasts"]["both_correct"]),
                 counts.get("silent_onset", 0), counts.get("immediate_eos", 0)]
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    report = load(args.log)
    print(table(report) if args.table else json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
