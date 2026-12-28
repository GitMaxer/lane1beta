"""Read-only, standard-library audit of completed sequential experiment logs."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def classify(row, case, eos):
    """Distinguish unavailable decisions from STOP errors and lexical errors."""
    ids = row["decision_ids"]
    ranks = row["full_rank"]
    target = case["target"]
    require(row["case_id"] == case["key"] and row["target"] == target
            and row["split"] == case["split"] and row["family"] == case["family"],
            "case identity changed")
    require(row["native_surface_verified"] and ranks and ranks[0]["target"] == target
            and ranks[0]["full_vocabulary_count"] == 50257, "missing full native observation")
    first = ranks[0]
    if first["eventful"]:
        require(ids and ids[0] == first["winner"] and 1 <= first["rank"] <= 50257
                and math.isfinite(first["margin"]), "first decision mismatch")
    else:
        require(not ids and first["rank"] is None and row["finish_reason"] == "no_mesh_event",
                "eventless onset has a token or a rank")
    selected_eos = bool(ids and ids[-1] == eos)
    require(selected_eos == row["learned_eos"] == (row["finish_reason"] == "learned_eos"),
            "termination mismatch")
    exact = ids == [target, eos] and not row["eventless_decisions"]
    require(row["exact_eos"] == exact, "inconsistent exact+EOS")
    if not ids:
        return "silent_onset"
    if ids[0] == eos:
        return "immediate_eos"
    if ids[0] != target:
        return "wrong_word"
    if exact:
        return "exact"
    return "silent_continuation" if row["eventless_decisions"] else "wrong_stop"


def lesson_plan(cases, family, wave):
    pairs = [[c for c in cases.values() if c["family"] == family and c["split"] == "train"
              and c["pair"] == f"{family}-train-{j}"] for j in (0, 1)]
    require(all(len(p) == 2 for p in pairs), "missing train pair")
    return [c["key"] for i in range(3) for j, pair in enumerate(pairs)
            for c in (pair[::-1] if (wave - 1 + (family == "B") + i + j) % 2 else pair)]


def summarize(records):
    stream = iter(records)

    def consume(stage):
        item = next(stream, None)
        require(item and item["stage"] == stage, f"expected {stage}, missing or reordered record")
        return item

    start = consume("start")
    order, eos = start["order"], start["eos"]
    require(start["schema"] == 1 and order in ("A", "B", "AB", "BA") and eos == 50256,
            "unsupported protocol")
    cases = {c["key"]: c for c in start["cases"]}
    require(len(cases) == len(start["cases"]) == 16 and
            Counter((c["family"], c["split"]) for c in cases.values()) ==
            Counter({(f, s): 4 for f in "AB" for s in ("train", "heldout")}),
            "expected sixteen distinct cases")
    panels, waves = {}, []
    ticks = 0

    def panel(label):
        measured = {}
        for key, case in cases.items():
            item = consume("free")
            require(item["label"] == label, "panel order mismatch")
            row = item["row"]
            status = classify(row, case, eos)
            measured[key] = {"status": status, "rank": row["full_rank"][0]["rank"],
                             "answer": row["observed_output"], "ticks": row["physical_ticks"]}
        restore = consume("restore")
        require(restore["label"] == label and restore["before"] == restore["after"]
                and restore["count"] == len(cases) and restore["after"]["clock"] == ticks,
                "failed physical restore or clock")
        if not ticks:
            require(restore["before"] == start["owner"], "initial state drift")
        by_family = {}
        for f in "AB":
            keys = [k for k in cases if cases[k]["family"] == f]
            exact = [k for k in keys if measured[k]["status"] == "exact"]
            by_family[f] = {
                "exact": exact,
                "heldout": [k for k in exact if cases[k]["split"] == "heldout"],
                "outcomes": dict(Counter(measured[k]["status"] for k in keys)),
            }
        panels[label] = {"families": by_family, "rows": measured, "owner": restore["after"]}

    panel("initial")
    protection = None
    for i, family in enumerate(order):
        if i:
            protection = consume("protection")
            require(protection["policy"] == start["policy"], "policy mismatch")
        for wave in range(1, 4):
            training = consume("train")
            require(training["family"] == family and training["wave"] == wave
                    and training["awake"] and training["ticks"] == 120, "unexpected physical dose")
            plan = lesson_plan(cases, family, wave)
            require(training["schedule"] == plan, "mismatched or heldout training schedule")
            credits = training["credits"]
            require([r["target"] for r in credits] == [t for key in plan for t in (cases[key]["target"], eos)],
                    "unmatched credit targets")
            require(training["updated"] == sum(r["updated"] for r in credits), "credit count mismatch")
            frame_ids = [t for r in credits for t in r["frames"]]
            require(frame_ids and frame_ids == sorted(set(frame_ids)) and ticks < frame_ids[0]
                    and frame_ids[-1] <= ticks + 120, "invalid credit chronology")
            ticks += 120
            waves.append({"label": f"{family}{120*wave}", "updated": training["updated"],
                          "eventless": training["eventless"],
                          "writes": sum(bool(r["delta"]) for r in credits),
                          "delta_sum": sum(r["delta"] or 0 for r in credits),
                          "skips": dict(Counter(r["skip"] for r in credits if r.get("skip"))),
                          "fractions": dict(Counter(str(r["fraction"]) for r in credits if "fraction" in r))})
            panel(waves[-1]["label"])
    terminal = consume("complete")
    require(terminal["owner"] == panels[waves[-1]["label"]]["owner"]
            and next(stream, None) is None, "invalid terminal state or trailing data")

    comparisons = {}
    if len(order) == 2:
        first, second = order
        before = panels[first+"360"]["families"]
        old = set(before[first]["exact"])
        new_before = set(before[second]["exact"])
        for dose in (120, 240, 360):
            current = panels[second+str(dose)]["families"]
            retained = old.intersection(current[first]["exact"])
            acquired = set(current[second]["exact"]) - new_before
            held = {k for k in cases if cases[k]["split"] == "heldout"}
            comparisons[str(dose)] = {
                "old_before": len(old), "old_retained": sorted(retained),
                "new_before": len(new_before), "new_acquired": sorted(acquired),
                "joint_screen": (len(old) == 8 and len(retained) >= 6 and len(acquired) >= 6
                                 and len(retained & held) >= 3 and len(acquired & held) >= 3),
            }
    return {"seed": start["seed"], "order": order, "policy": start["policy"],
            "source": start["source"], "protection": protection, "train_ticks": ticks,
            "waves": waves, "panels": panels, "comparisons": comparisons,
            "eval_ticks": sum(r["ticks"] for p in panels.values() for r in p["rows"].values()),
            "seconds": terminal["elapsed"], "release_permitted": False}


def load(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return summarize(json.loads(line) for line in handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    reports = [load(p) for p in parser.parse_args().logs]
    print(json.dumps(reports, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
