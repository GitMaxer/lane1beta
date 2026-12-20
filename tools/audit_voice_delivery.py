"""Audit logged silent-window FF delivery and voice outcomes without Torch."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re


RTOL = 1e-5
ATOL = 1e-6
GENERATE_FIELDS = ("prompt", "answer", "finish", "poles", "resonance", "ids",
                   "ticks", "spikes", "winners")
DELIVERY_FLOATS = ("before", "after", "down_mass", "open_mass", "moved", "layer_error")
DELIVERY_COUNTS = ("down_count", "wakes", "above", "metabolic", "blocked", "spikes")


def json_records(path: Path) -> list[dict]:
    """Read JSON objects only; limited_run's human-readable footer is ignored."""
    records = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.startswith("{"):
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: malformed JSON line") from exc
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_no}: expected a JSON object")
        records.append(value)
    return records


def load_cases(path: Path) -> list[dict]:
    cases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases must be a non-empty list")
    seen = set()
    for i, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ValueError(f"cases[{i}] must be an object")
        if "prompt" not in case or not isinstance(case["prompt"], str) or not case["prompt"].strip():
            raise ValueError(f"cases[{i}].prompt must be non-empty text")
        if "expected" not in case:
            raise ValueError(f"cases[{i}].expected is required; use null for unknown facts")
        if case["expected"] is not None and not isinstance(case["expected"], str):
            raise ValueError(f"cases[{i}].expected must be text or null")
        if case.get("expected") is None and case.get("probe") is not None \
                and not isinstance(case["probe"], str):
            raise ValueError(f"cases[{i}].probe must be text or null")
        prompt = case["prompt"]
        if prompt in seen:
            raise ValueError(f"duplicate case prompt: {prompt!r}")
        seen.add(prompt)
    return cases


def finite_nonnegative_float(value, label: str, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}.{label} must be a finite nonnegative number")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{where}.{label} must be a finite nonnegative number")
    return number


def nonnegative_int(value, label: str, where: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{where}.{label} must be an integer >= 0")
    return value


def check_close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=RTOL, abs_tol=ATOL)


def normalized(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold(), flags=re.UNICODE))


def delivery_records(row: dict, case_index: int, arm: str, tick_counts: list[int]) -> list[dict]:
    prompt = row["prompt"]
    records = row.get("delivery")
    if not isinstance(records, list):
        raise ValueError(f"arm {arm} case {case_index} {prompt!r}: delivery must be a list")
    expected_count = 2 * sum(max(0, ticks - 4) for ticks in tick_counts)
    if len(records) != expected_count:
        raise ValueError(
            f"arm {arm} case {case_index} {prompt!r}: expected {expected_count} delivery rows, got {len(records)}")
    seen_pairs = set()
    for j, delivery in enumerate(records):
        where = f"arm {arm} case {case_index} delivery[{j}]"
        if not isinstance(delivery, dict):
            raise ValueError(f"{where} must be an object")
        for key in ("tick", "column", *DELIVERY_FLOATS, *DELIVERY_COUNTS):
            if key not in delivery:
                raise ValueError(f"{where} missing {key}")
        tick = delivery["tick"]
        column = delivery["column"]
        if type(tick) is not int or tick < 0:
            raise ValueError(f"{where}.tick must be an integer >= 0")
        if type(column) is not int or column not in (0, 1):
            raise ValueError(f"{where}.column must be 0 or 1")
        pair = (tick, column)
        if pair in seen_pairs:
            raise ValueError(f"{where}: duplicate tick/column delivery {pair}")
        seen_pairs.add(pair)
        for key in DELIVERY_FLOATS:
            delivery[key] = finite_nonnegative_float(delivery[key], key, where)
        for key in DELIVERY_COUNTS:
            nonnegative_int(delivery[key], key, where)
        # Redistribution is mass-conserving. `before`/`after` are total FF
        # masses at the delivery boundary, and moved is the half-L1 transfer.
        if not check_close(delivery["before"], delivery["after"]):
            raise ValueError(f"{where}: FF mass is not conserved before/after")
        if delivery["moved"] > delivery["down_mass"] + ATOL:
            raise ValueError(f"{where}: moved FF exceeds available down-phase mass")
    by_column = {column: [] for column in (0, 1)}
    for delivery in records:
        by_column[delivery["column"]].append(delivery["tick"])
    for column, ticks in by_column.items():
        if any(b <= a for a, b in zip(ticks, ticks[1:])):
            raise ValueError(f"arm {arm} case {case_index}: delivery ticks not monotone in column {column}")
        if len(ticks) != expected_count // 2:
            raise ValueError(f"arm {arm} case {case_index}: wrong delivery tick count in column {column}")
    if set(by_column[0]) != set(by_column[1]):
        raise ValueError(f"arm {arm} case {case_index}: delivery columns do not share physical ticks")
    return records


def parse_free(row: dict, case: dict, case_index: int, arm: str,
               last_tick_by_column: dict[int, int]) -> dict:
    missing = [key for key in (*GENERATE_FIELDS, "arm", "parent", "delivery") if key not in row]
    if missing:
        raise ValueError(f"free row {case_index} missing fields: {missing}")
    if row["arm"] != arm or not isinstance(row["arm"], str):
        raise ValueError(f"free row {case_index}: arm label changed within its series")
    if row["prompt"] != case["prompt"]:
        raise ValueError(f"arm {arm}: question order differs at case {case_index}")
    if not isinstance(row["parent"], str) or not row["parent"]:
        raise ValueError(f"arm {arm} case {case_index}: parent must be a fingerprint string")
    if not isinstance(row["answer"], str) or not isinstance(row["finish"], str):
        raise ValueError(f"arm {arm} case {case_index}: answer and finish must be strings")
    for key in ("poles", "resonance", "ids", "ticks", "spikes", "winners"):
        if not isinstance(row[key], list):
            raise ValueError(f"arm {arm} case {case_index}: {key} must be a list")
    ids = row["ids"]
    if any(type(token) is not int for token in ids):
        raise ValueError(f"arm {arm} case {case_index}: ids must contain integers")
    ticks = [nonnegative_int(value, "ticks[]", f"arm {arm} case {case_index}")
             for value in row["ticks"]]
    spikes = [nonnegative_int(value, "spikes[]", f"arm {arm} case {case_index}")
              for value in row["spikes"]]
    winners = [nonnegative_int(value, "winners[]", f"arm {arm} case {case_index}")
               for value in row["winners"]]
    if not (len(ticks) == len(spikes) == len(winners)):
        raise ValueError(f"arm {arm} case {case_index}: token telemetry arrays have different lengths")
    # A silent final window has no token. Earlier complete BPE steps survive.
    if len(ticks) != len(ids) + int(row["finish"] == "no_mesh_event"):
        raise ValueError(f"arm {arm} case {case_index}: inconsistent token and window counts")
    if row.get("support") is not None and not isinstance(row["support"], dict):
        raise ValueError(f"arm {arm} case {case_index}: support must be an object or null")

    delivery = delivery_records(row, case_index, arm, ticks)
    for item in delivery:
        column = item["column"]
        prev_tick = last_tick_by_column.get(column)
        if prev_tick is not None and item["tick"] <= prev_tick:
            raise ValueError(f"arm {arm}: delivery tick is not monotone in column {column}")
        last_tick_by_column[column] = item["tick"]

    expected = case["expected"]
    if expected is not None:
        raw_match = row["answer"] == expected
        success = raw_match and row["finish"] == "learned_eos"
        if "expected" in row and row["expected"] != expected:
            raise ValueError(f"arm {arm} case {case_index}: logged expected conflicts with cases")
        outcome = "exact_with_eos" if success else ("empty" if not row["answer"] else "other")
    else:
        probe = case.get("probe")
        raw_match = isinstance(probe, str) and row["answer"] == probe
        success = raw_match and row["finish"] == "learned_eos"
        outcome = "probe_with_eos" if success else ("empty" if not row["answer"] else "other")
    if row["finish"] == "no_mesh_event" and outcome in {"exact_with_eos", "probe_with_eos"}:
        raise AssertionError("no_mesh_event cannot be a successful EOS response")
    event_numerator = sum(count > 0 for count in spikes)
    token_denominator = len(spikes)
    delivery_spikes = sum(item["spikes"] for item in delivery)
    ff_fractions_down = [item["down_mass"] / item["before"] for item in delivery
                         if item["before"] > 0]
    ff_fractions_open = [item["open_mass"] / item["before"] for item in delivery
                         if item["before"] > 0]
    return {
        "case_index": case_index,
        "group": case.get("group", "ungrouped"),
        "prompt": case["prompt"],
        "expected": expected,
        "probe": case.get("probe"),
        "answer": row["answer"],
        "first_word": row["answer"].split()[0] if row["answer"].split() else None,
        "finish": row["finish"],
        "ids": ids,
        "raw_match": raw_match,
        "eos": row["finish"] == "learned_eos",
        "success": success,
        "outcome": outcome,
        "no_mesh_event": row["finish"] == "no_mesh_event",
        "ticks": ticks,
        "recovery_ticks": sum(max(0, count - 4) for count in ticks),
        "spikes": spikes,
        "winners": winners,
        "token_event_numerator": event_numerator,
        "token_event_denominator": token_denominator,
        "delivery": delivery,
        "support": row.get("support"),
        "delivery_metrics": {
            "rows": len(delivery),
            "spikes": delivery_spikes,
            "spiking_rows": sum(item["spikes"] > 0 for item in delivery),
            "above_rows": sum(item["above"] > 0 for item in delivery),
            "down_mass": sum(item["down_mass"] for item in delivery),
            "open_mass": sum(item["open_mass"] for item in delivery),
            "before_mass": sum(item["before"] for item in delivery),
            "after_mass": sum(item["after"] for item in delivery),
            "moved": sum(item["moved"] for item in delivery),
            "peak_layer_error": max((item["layer_error"] for item in delivery), default=0.0),
            "wakes": sum(item["wakes"] for item in delivery),
            "wake_rows": sum(item["wakes"] > 0 for item in delivery),
            "down_count": sum(item["down_count"] for item in delivery),
            "blocked": sum(item["blocked"] for item in delivery),
            "metabolic": sum(item["metabolic"] for item in delivery),
            "mean_row_down_fraction": (sum(ff_fractions_down) / len(ff_fractions_down)
                                       if ff_fractions_down else None),
            "mean_row_open_fraction": (sum(ff_fractions_open) / len(ff_fractions_open)
                                       if ff_fractions_open else None),
        },
    }


def summarize_arm(label: str, rows: list[dict], parent: str) -> dict:
    category_counts = Counter(row["outcome"] for row in rows)
    delivery_rows = [entry for row in rows for entry in row["delivery"]]
    sum_before = sum(item["before"] for item in delivery_rows)
    sum_after = sum(item["after"] for item in delivery_rows)
    sum_down = sum(item["down_mass"] for item in delivery_rows)
    sum_open = sum(item["open_mass"] for item in delivery_rows)
    observe_moved_zero = (all(item["moved"] == 0.0 for item in delivery_rows)
                          if label == "observe" else None)
    return {
        "parent": parent,
        "rows": len(rows),
        "outcomes": {key: category_counts.get(key, 0)
                     for key in ("exact_with_eos", "probe_with_eos", "empty", "other")},
        "no_mesh_event_rows": sum(row["no_mesh_event"] for row in rows),
        "output_tokens": sum(len(row["ids"]) for row in rows),
        "token_event_numerator": sum(row["token_event_numerator"] for row in rows),
        "token_event_denominator": sum(row["token_event_denominator"] for row in rows),
        "delivery_event_numerator": sum(item["spikes"] > 0 for item in delivery_rows),
        "delivery_event_denominator": len(delivery_rows),
        "delivery_spike_sum": sum(item["spikes"] for item in delivery_rows),
        "delivery_rows": len(delivery_rows),
        "recovery_ticks": sum(row["recovery_ticks"] for row in rows),
        "mass_before": sum_before,
        "mass_after": sum_after,
        "mass_conserved": check_close(sum_before, sum_after),
        "ff_fraction_down": sum_down / sum_before if sum_before else None,
        "ff_fraction_open": sum_open / sum_before if sum_before else None,
        "peak_layer_error": max((item["layer_error"] for item in delivery_rows), default=0.0),
        "moved_total": sum(item["moved"] for item in delivery_rows),
        "moved_peak": max((item["moved"] for item in delivery_rows), default=0.0),
        "wakes_total": sum(item["wakes"] for item in delivery_rows),
        "wake_rows": sum(item["wakes"] > 0 for item in delivery_rows),
        "observe_moved_zero": observe_moved_zero,
        "cases": [{key: row[key] for key in
                   ("case_index", "group", "prompt", "expected", "probe", "answer",
                    "first_word", "finish", "raw_match", "eos", "success", "outcome",
                    "no_mesh_event", "ticks", "recovery_ticks", "token_event_numerator",
                    "token_event_denominator", "delivery_metrics", "support")}
                  for row in rows],
    }


def json_time(records: list[dict]) -> float | None:
    for record in records:
        for key in ("runtime_seconds", "elapsed_seconds", "wall_seconds"):
            value = record.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool) \
                    and math.isfinite(value) and value >= 0:
                return float(value)
    return None


def audit(cases: list[dict], log_path: Path) -> dict:
    records = json_records(log_path)
    if not records or records[0].get("stage") != "loaded":
        raise ValueError("first JSON record must be stage=loaded")
    if records[-1].get("stage") != "checked":
        raise ValueError("last JSON record must be stage=checked")
    if sum(record.get("stage") == "loaded" for record in records) != 1:
        raise ValueError("log must have exactly one loaded record")
    if sum(record.get("stage") == "checked" for record in records) != 1:
        raise ValueError("log must have exactly one checked record")
    loaded, checked = records[0], records[-1]
    for label, record in (("loaded", loaded), ("checked", checked)):
        for key in ("projector", "frozen"):
            if not isinstance(record.get(key), str) or not record[key]:
                raise ValueError(f"{label}.{key} must be a fingerprint string")
    if checked["projector"] != loaded["projector"] or checked["frozen"] != loaded["frozen"]:
        raise ValueError("checked projector/frozen fingerprints differ from loaded state")
    if not isinstance(checked.get("parent"), str) or not checked["parent"]:
        raise ValueError("checked.parent must be a fingerprint string")

    forks = [i for i, record in enumerate(records) if record.get("stage") == "fork"]
    if len(forks) != 1 or any(r.get("stage") != "prefix" for r in records[1:forks[0]]):
        raise ValueError("expected an optional prefix and a single fork")
    fork = records[forks[0]]
    if fork.get("parent") != checked["parent"]:
        raise ValueError("fork and restored fingerprints differ")
    free = records[forks[0]+1:-1]
    if not free or any(record.get("stage") != "free" for record in free):
        raise ValueError("between fork and checked, only stage=free records are allowed")
    arms: dict[str, list[dict]] = {}
    closed_arms = set()
    current_arm = None
    for record in free:
        label = record.get("arm")
        if not isinstance(label, str) or not label:
            raise ValueError("every free record needs a non-empty arm string")
        if label != current_arm:
            if current_arm is not None:
                closed_arms.add(current_arm)
            if label in closed_arms:
                raise ValueError(f"arm {label!r} is split into multiple non-contiguous series")
            current_arm = label
            arms.setdefault(label, [])
        arms[label].append(record)

    arm_reports = {}
    all_parents = set()
    all_delivery_rows = 0
    total_recovery = 0
    parent_by_arm = {}
    for label, rows in arms.items():
        if len(rows) != len(cases):
            raise ValueError(f"arm {label}: expected {len(cases)} free rows, got {len(rows)}")
        parent_values = {row.get("parent") for row in rows}
        if len(parent_values) != 1 or not isinstance(next(iter(parent_values)), str) \
                or not next(iter(parent_values)):
            raise ValueError(f"arm {label}: parent must be the same fingerprint on every row")
        parent = next(iter(parent_values))
        all_parents.add(parent)
        parent_by_arm[label] = parent
        last_tick_by_column = {0: None, 1: None}
        parsed_rows = [parse_free(row, case, index, label, last_tick_by_column)
                       for index, (case, row) in enumerate(zip(cases, rows, strict=True))]
        arm_report = summarize_arm(label, parsed_rows, parent)
        all_delivery_rows += arm_report["delivery_rows"]
        total_recovery += arm_report["recovery_ticks"]
        arm_reports[label] = arm_report
    if len(all_parents) != 1:
        raise ValueError("all arms must use the same initial parent fingerprint")
    if list(arm_reports) != fork.get("arms"):
        raise ValueError("observed arm order differs from declared arm order")
    parent = next(iter(all_parents))
    if checked["parent"] != parent:
        raise ValueError("checked.parent differs from the arm starting fingerprint")
    expected_delivery_rows = 2 * total_recovery
    if all_delivery_rows != expected_delivery_rows:
        raise ValueError("total delivery-row count does not equal two columns per recovery tick")

    observe_check = (arm_reports["observe"]["observe_moved_zero"]
                     if "observe" in arm_reports else None)
    if observe_check is False:
        raise ValueError("observe arm must have moved == 0 for every delivery row")
    total = {
        "arms": len(arms),
        "cases_per_arm": len(cases),
        "free_rows": len(free),
        "output_tokens": sum(report["output_tokens"] for report in arm_reports.values()),
        "no_mesh_event_rows": sum(report["no_mesh_event_rows"] for report in arm_reports.values()),
        "recovery_ticks": total_recovery,
        "delivery_rows": all_delivery_rows,
        "delivery_rows_expected": expected_delivery_rows,
        "mass_conserved_all_arms": all(report["mass_conserved"] for report in arm_reports.values()),
        "observe_moved_zero": observe_check,
    }
    grouped = defaultdict(dict)
    for label, report in arm_reports.items():
        for case_row in report["cases"]:
            group = case_row["group"] or "ungrouped"
            grouped[group].setdefault(label, []).append(case_row)
    group_reports = {}
    for group, per_arm in grouped.items():
        group_reports[group] = {}
        for label, rows in per_arm.items():
            group_reports[group][label] = {
                "count": len(rows),
                "exact_with_eos": sum(row["outcome"] == "exact_with_eos" for row in rows),
                "probe_with_eos": sum(row["outcome"] == "probe_with_eos" for row in rows),
                "empty": sum(row["outcome"] == "empty" for row in rows),
                "other": sum(row["outcome"] == "other" for row in rows),
                "answers": [{"prompt": row["prompt"], "answer": row["answer"],
                             "first_word": row["first_word"], "finish": row["finish"],
                             "success": row["success"]} for row in rows],
            }
    return {
        "log": str(log_path),
        "loaded": {"projector": loaded["projector"], "frozen": loaded["frozen"]},
        "checked": {"projector": checked["projector"], "frozen": checked["frozen"],
                    "parent": checked["parent"]},
        "runtime_seconds_from_json": json_time(records),
        "totals": total,
        "fork": fork,
        "prefix_length": forks[0] - 1,
        "arms": arm_reports,
        "groups": group_reports,
        "checks": {"arm_order_and_case_count": True,
                   "parent_same_across_arms": True,
                   "checked_matches_loaded": True,
                   "checked_parent_matches_arms": True,
                   "delivery_count_two_columns_per_recovery_tick": True,
                   "mass_conserved_rtol_1e-5_atol_1e-6": total["mass_conserved_all_arms"],
                   "observe_moved_zero": observe_check},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = load_cases(args.cases)
    report = audit(cases, args.log)
    report["cases_file"] = str(args.cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({
        "output": str(args.output),
        "totals": report["totals"],
        "runtime_seconds_from_json": report["runtime_seconds_from_json"],
        "arms": {label: {
            "outcomes": values["outcomes"],
            "delivery_event_numerator": values["delivery_event_numerator"],
            "delivery_event_denominator": values["delivery_event_denominator"],
            "ff_fraction_down": values["ff_fraction_down"],
            "ff_fraction_open": values["ff_fraction_open"],
            "peak_layer_error": values["peak_layer_error"],
            "moved_total": values["moved_total"],
            "wakes_total": values["wakes_total"],
            "observe_moved_zero": values["observe_moved_zero"],
        } for label, values in report["arms"].items()},
        "checks": report["checks"],
    }, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
