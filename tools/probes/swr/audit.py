"""Read-only, standard-library consistency checks for a finished SWR experiment."""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

from .priority import condition_windows, forgetting


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_rollout(row, case, tick):
    require(row["case_id"] == case["key"] and row["target"] == case["target"]
            and row["split"] == case["split"] and row["family"] == case["family"]
            and row["native_surface_verified"] and row["physical_ticks"] > 0,
            "wrong prompt, assignment or physical evidence")
    raw, ranks = row["raw_decisions"], row["full_rank"]
    require(len(raw) == len(ranks) == row["decision_count"] and 1 <= len(raw) <= 3,
            "missing decisions")
    chosen, stop, last = [], None, tick
    expected = [case["target"], 50256]
    for i, (decision, rank) in enumerate(zip(raw, ranks)):
        target = expected[i] if i < 2 and chosen == expected[:i] else None
        require(not stop and decision["position"] == rank["position"] == i
                and rank["target"] == target and rank["prefix"] == chosen
                and last <= rank["tick_before"] < rank["tick_after"] <= tick + row["physical_ticks"]
                and rank["full_vocabulary_count"] == decision["vocabulary"] == 50257
                and rank["eventful"] is decision["eventful"], "invalid prefix or decision")
        last = rank["tick_after"]
        if rank["eventful"]:
            token = decision["selected"]
            require(token == decision["argmax"] == rank["winner"] and 0 <= token < 50257
                    and decision["status"] == "selected_by_search", "wrong native winner")
            chosen.append(token)
            if token == 50256:
                stop = "learned_eos"
        else:
            require(decision["selected"] is None and decision["status"] == "no_mesh_event",
                    "selection without an event")
            stop = "no_mesh_event"
    require(chosen == row["decision_ids"] and row["finish_reason"] == (stop or "token_budget")
            and (stop or len(raw) == 3) and row["learned_eos"] == (stop == "learned_eos")
            and row["eventless_decisions"] == int(stop == "no_mesh_event")
            and row["exact_eos"] == (chosen == expected)
            and (chosen != expected or row["observed_output"] == case["color"]), "invalid free answer")
    return chosen == expected


def check_plan(log, risks, selective, *, epochs=None, interleaved_replays=0):
    cases = [r["case_id"] for r in log["bank"]]
    require(len(set(cases)) == len(cases) == len(risks)
            and set(cases) == set(risks) and log["selective"] is selective
            and log["risks"] == [risks[k]["risk"] for k in cases], "wrong episode risk")
    plan = log["plan"]
    if plan is None:
        require(not log["writes"], "write without physical admission")
        return []
    at = log["at"]
    require(at["phase"] == "nrem" and at["ado"] >= .35 and at["ach"] <= .4,
            "invalid SWR chemistry")
    k = plan["width"]
    if epochs is None:
        epochs = [0]*8
    require(k == 4 and len(cases) == len(epochs) >= k
            and all(type(age) is int and age >= 0 for age in epochs)
            and all(len(w) == k for w in plan["windows"]),
            "replay dose changed")
    errors = plan["errors"]
    require(len(errors) == len(cases) and all(0 <= v < math.inf for v in errors),
            "invalid SWR seed errors")
    # Mixed epochs alternate the 1.0 / 0.15 preference before risk conditioning.
    mixed = any(epochs) and not all(epochs)
    old = bool(interleaved_replays % 2)
    weights = [(v+1e-6) * (1. if not mixed or bool(age) == old else .15)
               for v, age in zip(errors, epochs)]
    total = math.fsum(weights)
    require(plan["interleaved"] is mixed and len(plan["prior"]) == len(errors)
            and all(math.isclose(p, w/total, rel_tol=1e-6)
                    for p, w in zip(plan["prior"], weights)), "wrong native prior")
    # Allow for FP32 reduction order at the auto-direction boundary.
    cutoff = 1.25 * math.fsum(errors) / len(errors)
    for i, path in enumerate(plan["windows"]):
        reverse = path[0] > path[-1]
        if i < k-1 or not math.isclose(errors[i], cutoff, rel_tol=1e-6):
            require(reverse == (i >= k-1 and errors[i] > cutoff), "wrong automatic direction")
        start = i if reverse else min(i, len(cases)-k)
        require(path == [start + (-1 if reverse else 1)*j for j in range(k)],
                "changed automatic direction or indices")
    conditional, scores = condition_windows(plan["prior"], plan["windows"], log["risks"])
    weights = conditional if selective else plan["prior"]
    require(scores == plan["scores"] and len(weights) == len(plan["probabilities"])
            and all(math.isclose(a, b, abs_tol=1e-7) for a, b in zip(weights, plan["probabilities"]))
            and math.isclose(sum(p*s for p, s in zip(weights, scores)), plan["expected"], abs_tol=1e-6),
            "wrong trajectory preference")
    actual = [r["index"] for r in log["writes"]]
    require(any(p > 0 and w == actual for p, w in zip(weights, plan["windows"]))
            and all(w["tick"] == at["tick"] and w["updates"] >= 0 and w["changed"] >= 0
                    and 0 <= w["l1"] < math.inf and (w["l1"] > 0) == (w["changed"] > 0)
                    for w in log["writes"]), "unsupported replay path")
    require(len(log["margins_before"]) == len(log["margins_after"]) == len(cases)
            and all(math.isfinite(v) for v in log["margins_before"] + log["margins_after"])
            and (not any(w["changed"] for w in log["writes"]) or log["before"] != log["after"]),
            "missing apical evidence")
    return [cases[w["index"]] for w in log["writes"] if w["updates"] and w["changed"]]


def check_sleep(sleep, start, log=None):
    gate = sleep["gate"]
    events = sleep["events"]
    require([(r["from"], r["to"]) for r in events] ==
            [("awake", "nrem"), ("nrem", "rem"), ("rem", "awake")]
            and [r["provenance"] for r in events] == ["requested", "natural", "natural"]
            and events[0]["tick"] == start
            and events[1]["tick"] == start + gate["nrem_ticks"] + 1
            and events[-1]["tick"] == sleep["state"]["tick"] and sleep["state"]["phase"] == "awake"
            and gate["adenosine_threshold"] == .35 and gate["swr_ach_max"] == .4
            and 0 <= gate["joint_gate_ticks"] <= gate["nrem_ticks"], "invalid bout")
    if not sleep["gate_open"]:
        require(sleep["skip"] and not sleep["replayed"] and not sleep["write"]["episodes_written"]
                and (log is None or log["plan"] is None), "unexplained SWR rejection")
        return
    require(gate["swr_attempted"] and gate["swr_attempt_sample_source"] == "physical_tick"
            and gate["joint_gate_ticks"] > 0 and not sleep["skip"]
            and 0 < gate["first_joint_gate_ms"] == gate["swr_attempt_elapsed_nrem_ms"]
            and sleep["write"]["episodes_seen"] == len(sleep["replayed"]), "SWR not physically triggered")
    if log is not None:
        require(log["at"]["tick"] == start + gate["first_joint_gate_ms"]
                and sleep["replayed"] == [r["index"] for r in log["writes"]]
                and sleep["write"]["apical_replay_updates"] == sum(r["updates"] for r in log["writes"]),
                "callback mismatch")


def check_transfer(change, entry, end, written, captures):
    if change is None:
        require(entry == end, "unrequested projector write")
        return
    admitted = [key for key in written if all(m["eventful"] for m in captures[key]["positions"])]
    require(change["before"] == entry and change["after"] == end and change["replayed"] == written
            and change["admitted"] == admitted, "unconfirmed teaching row")
    if not admitted:
        require(change["skip"] == "no_confirmed_pair" and entry == end, "write without teaching pair")
        return
    targets = sorted({m["target"] for k in admitted for m in captures[k]["positions"]})
    before, after = change["margins_before"], change["margins_after"]
    observed = [m["margin"] for c in captures.values() for m in c["positions"] if m["eventful"]]
    require(change["active"] == targets and change["frozen_before"] == change["frozen_after"]
            and len(before) == len(after) and before == observed
            and all(math.isfinite(v) for v in before + after)
            and sum(a > 0 for a in before) == change["protected"]
            and all(b >= a/2 for a, b in zip(before, after) if a > 0)
            and 0 <= change["movement"] <= change["cap"] + 1e-5
            and (entry == end) == (change["movement"] == 0), "unsafe installed transfer")


def audit(records):
    stream = iter(records)

    def take(stage):
        row = next(stream, None)
        require(row and row["stage"] == stage, f"expected {stage}")
        return row

    header = take("start")
    cases = {c["key"]: c for c in header["cases"]}
    order = header["order"]
    require(header["schema"] == "flat.swr.v1" and order in ("AB", "BA") and len(cases) == 16
            and header["owner"]["tick"] == 0
            and len({c["prompt"] for c in cases.values()}) == len(cases), "wrong protocol")
    panels, bouts, owners, scores = {}, {}, {}, {}

    def panel(name, tick, entry=None):
        data = take("panel")
        require(data["name"] == name and data["before"] == data["after"]
                and data["before"]["tick"] == tick and (entry is None or entry == data["before"])
                and set(data["rows"]) == set(cases), "unmatched evaluation panel")
        owners[name] = data["before"]
        rows = panels[name] = data["rows"]
        exact = [k for k, case in cases.items() if check_rollout(rows[k], case, tick)]
        scores[name] = dict(exact=exact, heldout=[k for k in exact if cases[k]["split"] == "heldout"],
                            silence=sum(bool(r["eventless_decisions"]) for r in rows.values()))
        return rows

    train = {k: c for k, c in cases.items() if c["split"] == "train"}
    require(len(train) == 8 and all(
        sum(c["family"] == f and c["split"] == s for c in cases.values()) == 4
        for f in "AB" for s in ("train", "heldout")), "wrong training panel")
    for pos, family in enumerate(order):
        for wave in range(1, 4):
            t = take("train")
            keys = [k for k in train if cases[k]["family"] == family]
            require(t["family"] == family and t["wave"] == wave and len(keys) == 4
                    and t["state"]["tick"] == 360*pos + wave*120 and t["state"]["phase"] == "awake"
                    and len(t["items"]) == 12 and all(t["items"].count(k) == 3 for k in keys)
                    and t["updates"] + t["eventless"] == 24 and 0 <= t["eventless"] <= 24
                    and t["attempts"] == 12 and t["stored"] == (4 if wave == 1 else 0),
                    "wrong training chronology")
        panel(("first", "learned")[pos], 360*(pos+1))

    early = take("early")
    require(early["entry"] == owners["learned"], "unmatched immediate sleep")
    g = early["gate"]
    require(g["adenosine_threshold"] == .35 and g["swr_ach_max"] == .4
            and g["adenosine_source"] == "mean_zone_ado"
            and g["swr_attempted"] == bool(g["joint_gate_ticks"])
            and (not g["joint_gate_ticks"] or (g["zone_ado_mean_max"] >= .35
                 and g["ach_observed_min"] <= .4 and g["swr_attempt_sample_source"] == "physical_tick"))
            and (g["swr_attempted"] or not early["write"]["episodes_seen"]),
            "modified early gate")
    require(not early["completed"] and early["end"]["phase"] == "nrem"
            and early["end"]["tick"] == 1220 and early["gate"]["nrem_ticks"] == 500,
            "wrong early exposure")
    rest = take("rest")
    tick = rest["end"]["tick"]
    require(rest["entry"] == early["entry"] and tick == 2320
            and all(s["phase"] == "awake" for s in rest["samples"])
            and [s["tick"] for s in rest["samples"]] == list(range(720, tick+1, 100)),
            "wrong awake interval")
    before = panel("before", tick, rest["end"])
    memory = take("memory")
    captures = memory["observations"]
    require(memory["entry"] == rest["end"] and set(captures) == set(train), "wrong capture bank")
    risks = {}
    for key, case in train.items():
        past = [panels["learned"][key]]
        if case["family"] == order[0]:
            past.insert(0, panels["first"][key])
        risks[key] = forgetting(past, before[key], 50256)
        rec = captures[key]
        require(rec["key"] == key and rec["split"] == "train" and rec["family"] == case["family"]
                and [m["target"] for m in rec["positions"]] == [case["target"], 50256]
                and rec["positions"][0]["feature_sha256"] == before[key]["full_rank"][0]["feature_sha256"]
                and rec["physical_ticks"] == rec["teacher_path_ticks"] + rec["scout_discarded_ticks"],
                "invalid teaching observation")
    require(memory["risks"] == risks, "priority does not follow free observations")
    forgotten = {k for k, r in risks.items() if r["reason"].startswith("lost_")}
    for label in ("native", "selective"):
        window = take("window")
        log = window["observation"]
        require(window["name"] == label and window["entry"] == rest["end"]
                and window["end"]["tick"] == tick+500 and window["end"]["phase"] == "nrem"
                and window["gate"]["nrem_ticks"] == 500 and window["gate"]["swr_attempted"]
                and window["gate"]["swr_attempt_sample_source"] == "physical_tick"
                and tick < log["at"]["tick"] <= tick+500, "unverified pre-regulation SWR")
        gate = window["gate"]
        require(gate["adenosine_threshold"] == .35 and gate["swr_ach_max"] == .4
                and gate["adenosine_source"] == "mean_zone_ado"
                and not gate["request_boundary_sample"]["swr_gates_overlap"]
                and gate["first_joint_gate_ms"] == gate["swr_attempt_elapsed_nrem_ms"]
                == log["at"]["tick"] - tick and gate["joint_gate_ticks"] > 0
                and gate["swr_attempt_time_ms"] == log["at"]["tick"],
                "SWR eligibility does not match the physical window")
        for episode in log["bank"]:
            case = train.get(episode["case_id"])
            require(case is not None and episode["targets"] == [case["target"], 50256]
                    and episode["key"].endswith(f":-1:{case['target']}:50256"),
                    "mismatched episode target")
        writes = window["write"]
        require(len(writes["locators"]) == len(log["writes"]) == writes["episodes_seen"]
                and sum(w["updates"] for w in log["writes"]) == writes["apical_replay_updates"]
                and sum(w["updates"] > 0 for w in log["writes"]) == writes["episodes_written"],
                "inconsistent SWR writes")
        for w, locator in zip(log["writes"], writes["locators"]):
            require(locator["pair_id"] == log["bank"][w["index"]]["pair_id"]
                    and locator["target_position"] == 1 and locator["target_token_id"] == 50256
                    and locator["apical_replay_updates"] == w["updates"],
                    "wrong terminal pair at callback")
        if label == "native":
            control = take("recovery_control")
            require(control["entry"]["tick"] == tick+500 and control["budget"] == 4096
                    and (control["completed"] or control["state"]["tick"] == tick+control["budget"])
                    and control["state"]["tick"] <= tick+control["budget"]
                    and control["completed"] == (control["state"]["phase"] == "awake"),
                    "invalid recovery control")
        prefix = take("nrem")
        require(prefix["regulation"] == "phase" and prefix["from_tick"] == tick+500,
                "regulation started outside registered boundary")
        require(prefix["entry"] == rest["end"] and prefix["name"] == label
                and prefix["fork"]["tick"] == tick+1999, "unmatched NREM prefix")
        written = check_plan(log, risks, label == "selective")
        if label == "native":
            baseline = log
        else:
            require(log["bank"] == baseline["bank"] and log["at"] == baseline["at"]
                    and log["before"] == baseline["before"]
                    and all(log["plan"][k] == baseline["plan"][k] for k in ("prior", "errors", "windows")),
                    "unmatched SWR onset")
        for extra in (False, True):
            name = label + ("_transfer" if extra else "")
            w = take("wake")
            end, change = w["end"], w["change"]
            sleep = w["sleep"]
            require(w["name"] == name and prefix["fork"] == w["fork"]
                    and change["tick"] == sleep["events"][1]["tick"]
                    and end["tick"] == sleep["state"]["tick"]
                    and extra == (change["transfer"] is not None), "unmatched wake boundary")
            require(sleep["write"] == window["write"]
                    and sleep["gate"]["swr_attempt_time_ms"] == gate["swr_attempt_time_ms"]
                    and end["tick"] - tick <= control["budget"], "unmatched post-SWR continuation")
            check_sleep(sleep, tick, log)
            check_transfer(change["transfer"], prefix["fork"]["projector"], end["projector"],
                           written, captures)
            panel(name, end["tick"], end)
            if extra:
                require(owners[label]["tick"] == end["tick"] and sleep == unassisted,
                        "paired sleep trajectory changed")
            else:
                unassisted = sleep
            exact = set(scores[name]["exact"])
            prior = set(scores["before"]["exact"])
            scores[name].update(kept=sorted(prior & exact), gained=sorted(exact-prior),
                                lost=sorted(prior-exact), recovered_train=sorted(forgotten & exact))
        plan = log["plan"]
        counts = [sum(log["bank"][i]["case_id"] in forgotten for i in path)
                  for path in plan["windows"]]
        # The sampler accepts FP32 weights. Normalize the logged values before
        # aggregating probabilities, even when their sum rounds to 1 in FP32.
        joint = list(zip(plan["probabilities"], counts))
        total = math.fsum(p for p, _ in joint)
        bouts[label] = dict(written=written, plan=plan, at=log["at"],
                            forgotten_written=sorted(forgotten.intersection(written)),
                            expected_forgotten=math.fsum(p*n for p, n in joint)/total,
                            all_forgotten_probability=math.fsum(
                                p for p, n in joint if n == plan["width"])/total,
                            l1=sum(r["l1"] for r in log["writes"]))
    last = take("complete")
    require(last["source"] == header["source"] and last["restored"] == rest["end"]
            and next(stream, None) is None, "missing rollback or trailing rows")
    return dict(order=order, seed=header["seed"], scores=scores, risks=risks, bouts=bouts,
                forgotten_train=sorted(forgotten),
                seconds=last["seconds"], early_attempt=early["gate"]["swr_attempted"],
                control=control)


def load(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return audit(json.loads(line) for line in stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    print(json.dumps(load(parser.parse_args().log), indent=2, allow_nan=False))
