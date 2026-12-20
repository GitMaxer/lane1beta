"""Re-score mesh-voice JSONL logs against explicit known/unknown cases."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import unicodedata


def load_json_lines(path: Path) -> list[dict]:
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.startswith("{"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON record") from exc
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{line_number}: expected JSON object")
        records.append(record)
    return records


def load_cases(path: Path) -> list[dict]:
    cases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases must be a non-empty JSON list")
    seen = set()
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ValueError(f"cases[{index}] must be an object")
        missing = {"prompt", "group", "expected"} - set(case)
        if missing:
            raise ValueError(f"cases[{index}] is missing fields: {sorted(missing)}")
        if not isinstance(case.get("prompt"), str) or not case["prompt"].strip():
            raise ValueError(f"cases[{index}].prompt must be non-empty text")
        if not isinstance(case.get("group"), str) or not case["group"].strip():
            raise ValueError(f"cases[{index}].group must be non-empty text")
        expected = case.get("expected")
        probe = case.get("probe")
        lure = case.get("lure")
        if expected is not None and (not isinstance(expected, str) or not expected.strip()):
            raise ValueError(f"cases[{index}].expected must be non-empty text or null")
        if probe is not None and (not isinstance(probe, str) or not probe.strip()):
            raise ValueError(f"cases[{index}].probe must be non-empty text or null")
        if lure is not None and (not isinstance(lure, str) or not lure.strip()):
            raise ValueError(f"cases[{index}].lure must be non-empty text or null")
        prompt = case["prompt"].strip()
        if prompt in seen:
            raise ValueError(f"duplicate case prompt: {prompt!r}")
        seen.add(prompt)
    return cases


def normalized(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"\w+", folded, flags=re.UNICODE))


def numbers(values, label: str, prompt: str) -> list[float] | None:
    if values is None:
        return None
    if not isinstance(values, list):
        raise ValueError(f"{prompt}: {label} must be a list or null")
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{prompt}: {label} entries must be numeric")
        value = float(value)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{prompt}: {label} entries must be finite and nonnegative")
        result.append(value)
    return result


def classify(case: dict, row: dict) -> tuple[str, bool]:
    answer = row.get("answer")
    answer_text = answer.strip() if isinstance(answer, str) else ""
    empty = (not answer_text or
             (not row.get("ids") and row.get("finish") == "no_mesh_event"))
    expected = case.get("expected")
    probe = case.get("probe")
    lure = case.get("lure")
    lure_match = bool(lure and normalized(lure) in normalized(answer_text))
    if empty:
        return "empty", lure_match
    if lure_match:
        return "foreign_fact", True
    if expected is not None:
        gold = row.get("gold")
        ids = row.get("ids")
        if "expected" not in row or not isinstance(gold, list):
            raise ValueError(f"{case['prompt']!r}: known case needs evaluate expected and gold")
        ids_match = isinstance(ids, list) and isinstance(gold, list) and ids == gold
        content_match = answer == expected
        full_eos = ids_match and row.get("finish") == "learned_eos"
        if "exact" in row and bool(row["exact"]) != ids_match:
            raise ValueError(f"{case['prompt']!r}: logged exact flag contradicts IDs/gold")
        if row.get("expected") != expected:
            raise ValueError(f"{case['prompt']!r}: logged expected text differs from cases")
        return ("exact_with_eos" if full_eos and content_match else "other"), lure_match
    if "gold" in row or "expected" in row:
        raise ValueError(f"{case['prompt']!r}: unknown case unexpectedly has gold/expected")
    if probe is not None and answer == probe and row.get("finish") == "learned_eos":
        return "probe_match", lure_match
    return "other", lure_match


def loaded_hash(records: list[dict], path: Path):
    loaded = [record for record in records if record.get("stage") == "loaded"]
    if len(loaded) != 1:
        raise ValueError(f"{path}: expected exactly one loaded record, got {len(loaded)}")
    record = loaded[0]
    value = next((record[key] for key in ("projector", "W_hash", "w_hash", "projector_hash")
                  if isinstance(record.get(key), str)), None)
    return value, record


def score_run(label: str, path: Path, cases: list[dict]) -> dict:
    records = load_json_lines(path)
    w_hash, loaded = loaded_hash(records, path)
    free = [record for record in records if record.get("stage") == "free"]
    if len(free) != len(cases):
        raise ValueError(f"{path}: expected {len(cases)} free records, got {len(free)}")

    details = []
    grouped = defaultdict(list)
    for index, (case, row) in enumerate(zip(cases, free, strict=True)):
        if row.get("prompt") != case["prompt"]:
            raise ValueError(f"{path}: free[{index}] prompt is out of case order")
        if not isinstance(row.get("answer"), str):
            raise ValueError(f"{path}: free[{index}] is missing string answer")
        support = row.get("support")
        if support is not None and not isinstance(support, dict):
            raise ValueError(f"{path}: free[{index}].support must be object or null")
        ids = row.get("ids")
        if not isinstance(ids, list):
            raise ValueError(f"{path}: free[{index}].ids must be a list")
        ticks = numbers(row.get("ticks"), "ticks", case["prompt"])
        spikes = numbers(row.get("spikes"), "spikes", case["prompt"])
        winners = numbers(row.get("winners"), "winners", case["prompt"])
        if spikes is not None and winners is not None and len(spikes) != len(winners):
            raise ValueError(f"{path}: {case['prompt']!r} has mismatched spike/winner arrays")
        if ticks is not None and (spikes is not None and len(ticks) != len(spikes)
                                  or winners is not None and len(ticks) != len(winners)):
            raise ValueError(f"{path}: {case['prompt']!r} has mismatched physical arrays")
        category, lure_match = classify(case, row)
        if case["expected"] is None and category == "other" and any(
                answer and answer == row["answer"] for answer in (c["expected"] for c in cases)):
            category = "foreign_fact"
        if (ticks is None or spikes is None or winners is None or len(ticks) < len(ids)
                or any(not s or not w for s, w in zip(spikes[:len(ids)], winners[:len(ids)]))):
            raise ValueError(f"{path}: missing physical evidence at {case['prompt']!r}")
        event_count = (sum(s > 0 and w > 0 for s, w in zip(spikes, winners))
                       if spikes is not None and winners is not None else None)
        generated = row["answer"]
        item = {
            "index": index,
            "prompt": case["prompt"],
            "group": case["group"],
            "answer": generated,
            "first_word": generated.split()[0] if generated.split() else None,
            "finish": row.get("finish"),
            "category": category,
            "lure_match": lure_match,
            "probe": case.get("probe"),
            "expected": case.get("expected"),
            "gold": row.get("gold"),
            "ids": ids, "poles": row.get("poles"), "resonance": row.get("resonance"),
            "exact_token_match": (row.get("ids") == row.get("gold")
                                  if isinstance(row.get("gold"), list) else None),
            "ticks": row.get("ticks"),
            "tick_total": sum(ticks) if ticks is not None else None,
            "events": event_count,
            "zonal_spikes": spikes,
            "mesh_winners": winners,
            "support": support,
        }
        details.append(item)
        grouped[case["group"]].append(item)

    category_names = ("exact_with_eos", "probe_match", "foreign_fact", "empty", "other")
    group_reports = {}
    for group, items in grouped.items():
        counts = Counter(item["category"] for item in items)
        group_reports[group] = {
            "cases": len(items),
            "categories": {name: counts.get(name, 0) for name in category_names},
            "average_ticks": (sum(item["tick_total"] for item in items
                                   if item["tick_total"] is not None)
                              / max(1, sum(item["tick_total"] is not None for item in items))),
            "ticks_observed": sum(item["tick_total"] or 0 for item in items),
            "tick_records": sum(item["tick_total"] is not None for item in items),
            "events": sum(item["events"] or 0 for item in items),
            "event_records": sum(item["events"] is not None for item in items),
            "answers": [{"prompt": item["prompt"], "answer": item["answer"],
                         "first_word": item["first_word"], "category": item["category"]}
                        for item in items],
        }
    return {
        "label": label,
        "log": str(path),
        "loaded": {"control": loaded.get("control"), "cfg": loaded.get("cfg"),
                   "W_hash": w_hash},
        "totals": {
            "cases": len(details),
            "categories": {name: sum(item["category"] == name for item in details)
                           for name in category_names},
            "ticks_observed": sum(item["tick_total"] or 0 for item in details),
            "tick_records": sum(item["tick_total"] is not None for item in details),
            "events": sum(item["events"] or 0 for item in details),
            "event_records": sum(item["events"] is not None for item in details),
            "lure_matches": sum(item["lure_match"] for item in details),
        },
        "groups": group_reports,
        "rows": details,
    }


def pairwise_comparisons(runs: dict[str, dict]) -> list[dict]:
    labels = list(runs)
    comparisons = []
    for i, left_label in enumerate(labels):
        for right_label in labels[i + 1:]:
            left, right = runs[left_label], runs[right_label]
            left_rows, right_rows = left["rows"], right["rows"]
            if [r["prompt"] for r in left_rows] != [r["prompt"] for r in right_rows]:
                raise ValueError(f"Paired runs {left_label}/{right_label} do not align by prompt")
            paired = []
            for a, b in zip(left_rows, right_rows, strict=True):
                paired.append({
                    "prompt": a["prompt"],
                    "category_changed": a["category"] != b["category"],
                    "answer_changed": normalized(a["answer"]) != normalized(b["answer"]),
                    "first_word_changed": normalized(a["first_word"] or "")
                    != normalized(b["first_word"] or ""),
                    "finish_changed": a["finish"] != b["finish"],
                    "tick_delta_right_minus_left": (
                        b["tick_total"] - a["tick_total"]
                        if a["tick_total"] is not None and b["tick_total"] is not None else None),
                    "event_delta_right_minus_left": (
                        b["events"] - a["events"]
                        if a["events"] is not None and b["events"] is not None else None),
                })
            comparisons.append({
                "left": left_label,
                "right": right_label,
                "W_hash_equal": (left["loaded"]["W_hash"] == right["loaded"]["W_hash"]
                                 if left["loaded"]["W_hash"] is not None
                                 and right["loaded"]["W_hash"] is not None else None),
                "category_changes": sum(row["category_changed"] for row in paired),
                "answer_changes": sum(row["answer_changed"] for row in paired),
                "first_word_changes": sum(row["first_word_changed"] for row in paired),
                "finish_changes": sum(row["finish_changed"] for row in paired),
                "paired_rows": paired,
            })
    return comparisons


def parse_run(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise argparse.ArgumentTypeError("run must be label=log")
    label, path = spec.split("=", 1)
    if not label.strip() or not path.strip():
        raise argparse.ArgumentTypeError("run must be label=log with both values non-empty")
    return label.strip(), Path(path.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--runs", type=parse_run, nargs="+", required=True,
                        help="One or more run specs: label=log.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = load_cases(args.cases)
    labels = [label for label, _ in args.runs]
    if len(set(labels)) != len(labels):
        parser.error("run labels must be unique")
    scored = {label: score_run(label, path, cases) for label, path in args.runs}
    report = {
        "cases_file": str(args.cases),
        "case_count": len(cases),
        "runs": scored,
        "paired_comparisons": pairwise_comparisons(scored),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output": str(args.output), "cases": len(cases),
                      "runs": list(scored)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
