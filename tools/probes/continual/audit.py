"""Read-only, standard-library audit of completed sequential experiment logs."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    canonical = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


# data_sha256(list(range(50257))) in Flat's native ledger.
VOCAB_ORDER = "fb4797e1d0df6c4abe57194b37b89d779c1e13427a43a9679786dd7da403a47d"


def verify_decisions(row, clock):
    """Cross-check the raw choices against all observed positions, including STOP."""
    ranks, raw = row["full_rank"], row["raw_decisions"]
    require(row["observed_vocab_order_sha256"] == VOCAB_ORDER and
            1 <= len(ranks) == len(raw) == row["decision_count"] <= 3,
            "vocabulary order or trace length mismatch")
    ids, prev, cost, end = [], clock, 0, None
    for pos, (r, d) in enumerate(zip(ranks, raw)):
        left, right = r["tick_before"], r["tick_after"]
        require(prev <= left < right <= clock + row["physical_ticks"]
                and r["physical_frame_ticks"] == list(range(left+1, right+1)),
                "invalid physical decision window")
        cost += right - left
        prev = right
        eos = d["raw_eos"]
        expected = [row["target"], 50256]
        target = expected[pos] if pos < 2 and ids == expected[:pos] else None
        require(end is None and r["prefix"] == ids and r["target"] == target
                and r["position"] == pos == d["position"]
                and r["eventful"] is d["eventful"] is eos["available"]
                and d["vocabulary"] == r["full_vocabulary_count"] == 50257
                and eos["eos_token_id"] == 50256, "decision ledger mismatch")
        if r["eventful"]:
            token = d["selected"]
            require(d["status"] == "selected_by_search" and type(token) is int
                    and 0 <= token < 50257 and token == d["argmax"] == r["winner"]
                    == eos["winner_token_id"], "argmax mismatch")
            ids.append(token)
            if token == 50256:
                end = "learned_eos"
        else:
            require(d["selected"] is None and d["status"] == "no_mesh_event",
                    "unexpected eventless selection")
            end = "no_mesh_event"
    require(ids == row["decision_ids"] and row["surface_ids"] == [t for t in ids if t != 50256]
            and row["eventless_decisions"] == int(end == "no_mesh_event")
            and cost == row["observed_distribution_ticks"]
            and row["finish_reason"] == (end or "token_budget")
            and (end or len(ranks) == 3), "incomplete or inconsistent decoder trace")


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
    require(not exact or row["observed_output"] == case["color"], "incorrect exact surface")
    if not ids:
        return "silent_onset"
    if ids[0] == eos:
        return "immediate_eos"
    if ids[0] != target:
        return "wrong_word"
    if exact:
        return "exact"
    return "silent_continuation" if row["eventless_decisions"] else "wrong_stop"


def color_contrasts(cases, results):
    """Require both answers for each object. A constant color cannot pass."""
    groups = {}
    for case in cases:
        key = case["key"]
        groups.setdefault(case["pair"], []).append(key)
    require(len(groups) * 2 == len(cases) == len(results)
            and all(len(keys) == 2 for keys in groups.values()), "unbalanced contrast")
    labels = {c["key"]: (c["family"], c["split"], c["color"]) for c in cases}
    require(labels.keys() == results.keys(), "contrast identity mismatch")
    require(all(labels[a][:2] == labels[b][:2] and labels[a][2] != labels[b][2]
                for a, b in groups.values()), "invalid color contrast")
    correct = [pair for pair, keys in groups.items()
               if all(results[k]["status"] == "exact" for k in keys)]
    return {"both_correct": sorted(correct), "pairs": len(groups),
            "answers": dict(Counter(r["answer"] for r in results.values()))}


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
    require(start["policy"] in ("stock", "hard", "adaptive", "compensated"), "unknown policy")
    require(start["schema"] == 1 and order in ("A", "B", "AB", "BA") and eos == 50256,
            "unsupported protocol")
    cases = {c["key"]: c for c in start["cases"]}
    require(len(cases) == len(start["cases"]) == 16 and
            Counter((c["family"], c["split"]) for c in cases.values()) ==
            Counter({(f, s): 4 for f in "AB" for s in ("train", "heldout")}),
            "expected sixteen distinct cases")
    panels, waves, prefix = {}, [], []
    ticks = 0

    def panel(label):
        measured = {}
        for key, case in cases.items():
            item = consume("free")
            require(item["label"] == label, "panel order mismatch")
            row = item["row"]
            status = classify(row, case, eos)
            verify_decisions(row, ticks)
            if ticks <= 360:
                prefix.append(digest(row))
            measured[key] = {"status": status, "rank": row["full_rank"][0]["rank"],
                             "first_read_sha256": row["full_rank"][0]["feature_sha256"],
                             "margin": row["full_rank"][0]["margin"],
                             "answer": row["observed_output"], "ticks": row["physical_ticks"]}
        restore = consume("restore")
        require(restore["label"] == label and restore["before"] == restore["after"]
                and restore["count"] == len(cases) and restore["after"]["clock"] == ticks,
                "failed physical restore or clock")
        if ticks <= 360:
            prefix.append(digest(restore["after"]))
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
        panels[label] = {"families": by_family, "rows": measured, "owner": restore["after"],
                         "contrasts": color_contrasts(cases.values(), measured)}

    panel("initial")
    idle_ticks = 0
    if start.get("idle_first"):
        idle = consume("idle")
        require(len(order) == 1 and start["policy"] == "stock" and idle["phase"] == "awake"
                and idle["clocks"] == list(range(1, 361))
                and idle["before"] == idle["after"]
                and idle["after"][1] == start["owner"]["projector"], "invalid idle control")
        ticks = idle_ticks = 360
        panel("idle360")
        require(panels["idle360"]["owner"]["projector"] == start["owner"]["projector"],
                "idle projector mismatch")
    protection = None
    for i, family in enumerate(order):
        if i:
            protection = consume("protection")
            require(protection["policy"] == start["policy"], "policy mismatch")
            if start.get("shared_first_stage") or "entry" in protection:
                require(protection.get("entry") == panels[order[0]+"360"]["owner"],
                        "branch entry mismatch")
            if start["policy"] != "stock":
                count = sum(w["updated"] for w in waves)
                require(protection["observations"] == count
                        and 0 < protection["basis_rank"] <= count
                        and (start["policy"] == "hard" or 0 < protection["correct_rows"] <= count)
                        and protection["margin_fraction"] == .5, "invalid reference protection")
        for wave in range(1, 4):
            training = consume("train")
            require(training["family"] == family and training["wave"] == wave
                    and training["awake"] and training["ticks"] == 120, "unexpected physical dose")
            if idle_ticks or "wave_idx" in training:
                require(training["wave_idx"] == ticks // 120 + 1, "wrong global wave")
            plan = lesson_plan(cases, family, wave)
            require(training["schedule"] == plan, "mismatched or heldout training schedule")
            credits = training["credits"]
            require([r["target"] for r in credits] == [t for key in plan for t in (cases[key]["target"], eos)],
                    "unmatched credit targets")
            require(training["updated"] == sum(r["updated"] for r in credits), "credit count mismatch")
            if all("eventful" in r for r in credits):
                require(sum(not r["eventful"] for r in credits) == training["eventless"],
                        "eventless credit count mismatch")
            frame_ids = [t for r in credits for t in r["frames"]]
            require(frame_ids and frame_ids == sorted(set(frame_ids)) and ticks < frame_ids[0]
                    and frame_ids[-1] <= ticks + 120, "invalid credit chronology")
            if i == 0:
                # The baseline and guarded observers expose different diagnostics.
                # Match all common physical credit fields exactly.
                common = [[r[k] for k in ("target", "updated", "delta", "frames")] for r in credits]
                prefix.append(digest(credits if start.get("shared_first_stage") else common))
            require(all(r["delta"] is None or math.isfinite(r["delta"]) and r["delta"] >= 0
                        for r in credits), "invalid update norm")
            if i and start["policy"] != "stock":
                frozen = training["frozen_sha256"]
                require(frozen and (wave == 1 or frozen == waves[3]["frozen_sha256"]),
                        "frozen writer mismatch")
                for r in credits:
                    if not r["updated"]:
                        continue
                    if r["target"] == eos and r["winner"] == eos:
                        require(r.get("skip") == "already_correct_eos" and r["delta"] == 0,
                                "redundant EOS receipt mismatch")
                    elif r.get("skip") == "no_feasible_step":
                        require(r["delta"] == 0, "infeasible step was applied")
                    elif start["policy"] != "hard":
                        require(r["fraction"] in (1., .5, .25, .125, .0625, .03125, 0.)
                                and math.isfinite(r["min_slack"]) and r["min_slack"] >= 0,
                                "invalid accepted margin")
            ticks += 120
            waves.append({"label": f"{family}{120*wave}", "updated": training["updated"],
                          "eventless": training["eventless"],
                          "frozen_sha256": training.get("frozen_sha256"),
                          "writes": sum(bool(r["delta"]) for r in credits),
                          "delta_sum": sum(r["delta"] or 0 for r in credits),
                          "skips": dict(Counter(r["skip"] for r in credits if r.get("skip"))),
                          "fractions": dict(Counter(str(r["fraction"]) for r in credits if "fraction" in r))})
            panel(waves[-1]["label"])
    transfer, transfer_contrasts = {}, {}
    if start.get("transfer"):
        extra = consume("transfer")["cases"]
        require(len(extra) == 16 and len({c["prompt"] for c in extra + start["cases"]}) == 32,
                "transfer overlap")
        for c in extra:
            variant, base = c["key"].split("-", 1)
            require(variant in ("swapped", "novel") and variant == c["contrast"]
                    and c["pair"] == f"{variant}-{cases[base]['pair']}"
                    and cases[base]["split"] == c["split"] == "heldout"
                    and all(c[k] == cases[base][k] for k in ("color", "family", "target")),
                    "transfer label mismatch")
            item = consume("free")
            require(item["label"] == "transfer" and c["key"] not in transfer,
                    "invalid transfer row")
            r = item["row"]
            verify_decisions(r, ticks)
            transfer[c["key"]] = {"status": classify(r, c, eos), "answer": r["observed_output"],
                                  "ticks": r["physical_ticks"],
                                  "original": panels[waves[-1]["label"]]["rows"][base]["status"]}
        restore = consume("restore")
        require(restore["label"] == "transfer" and restore["count"] == 16 and
                restore["before"] == restore["after"] == panels[waves[-1]["label"]]["owner"],
                "transfer panel changed owner")
        for variant in ("swapped", "novel"):
            subset = [c for c in extra if c["contrast"] == variant]
            transfer_contrasts[variant] = color_contrasts(subset, {c["key"]: transfer[c["key"]]
                                                                  for c in subset})
    terminal = consume("complete")
    require(terminal.get("source", start["source"]) == start["source"], "source changed")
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
            original = panels[first+"360"]["rows"]
            measured = panels[second+str(dose)]["rows"]
            changed = [k for k in sorted(old)
                       if original[k]["first_read_sha256"] != measured[k]["first_read_sha256"]]
            comparisons[str(dose)] = {
                "old_changed_first_reads": changed,
                "old_before": len(old), "old_retained": sorted(retained),
                "new_before": len(new_before), "new_acquired": sorted(acquired),
                "joint_screen": (len(old) == 8 and len(retained) >= 6 and len(acquired) >= 6
                                 and len(retained & held) >= 3 and len(acquired & held) >= 3),
            }
    return {"seed": start["seed"], "order": order, "policy": start["policy"],
            "shared_first_stage": start.get("shared_first_stage", False),
            "first_stage_sha256": digest(prefix), "panel_sha256": digest(start["cases"]),
            "assets": start.get("assets"), "torch": start.get("torch"),
            "source": start["source"], "protection": protection,
            "train_ticks": ticks - idle_ticks, "idle_ticks": idle_ticks,
            "waves": waves, "panels": panels, "comparisons": comparisons,
            "transfer": transfer, "transfer_contrasts": transfer_contrasts,
            "eval_ticks": (sum(r["ticks"] for p in panels.values() for r in p["rows"].values())
                           + sum(r["ticks"] for r in transfer.values())),
            "seconds": terminal["elapsed"], "release_permitted": False}


def paired(reference, candidate):
    """Match the entire first stage before reporting any differences."""
    require(reference["policy"] == "stock" and candidate["policy"] != "stock",
            "expected stock then protected")
    for key in ("seed", "order", "torch", "assets", "panel_sha256", "first_stage_sha256"):
        require(reference[key] == candidate[key], f"unmatched {key}")
    require(len(reference["order"]) == 2, "need a sequential experiment")
    for key in ("runtime_source_sha256", "diagnostic_source_sha256"):
        require(reference["source"][key] == candidate["source"][key], f"unmatched {key}")
    require(reference["shared_first_stage"] == candidate["shared_first_stage"],
            "different first-stage protocol")
    if reference["shared_first_stage"]:
        require(reference["source"] == candidate["source"], "different shared-prefix runner")
    scores = {}
    for dose in ("120", "240", "360"):
        a, b = [r["comparisons"][dose] for r in (reference, candidate)]
        scores[dose] = {k: {"gained": sorted(set(b[k]) - set(a[k])),
                            "lost": sorted(set(a[k]) - set(b[k]))}
                        for k in ("old_retained", "new_acquired")}
    return {"first_stage_matched": True, "changes": scores,
            "reference": reference, "candidate": candidate}


def load(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return summarize(json.loads(line) for line in handle)


def table(reports):
    """Render the measured panels, including failures and extra wording checks."""
    lines = ["| Order | Policy | Stage | A /8 | Held A /4 | B /8 | Held B /4 | Immediate EOS /16 | Silent onset /16 |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for report in reports:
        def add(label, rows):
            outcomes = Counter(r["status"] for r in rows.values())
            correct = [key for key, r in rows.items() if r["status"] == "exact"]
            scores = []
            for family in "AB":
                scores.extend((sum(k.startswith(family + "-") for k in correct),
                               sum(k.startswith(family + "-heldout-") for k in correct)))
            order = ("idle+" if report["idle_ticks"] else "") + report["order"]
            cells = [order, report["policy"], label, *scores,
                     outcomes["immediate_eos"], outcomes["silent_onset"]]
            lines.append("| " + " | ".join(map(str, cells)) + " |")
        for label, panel in report["panels"].items():
            add(label, panel["rows"])

    extra = [r for r in reports if r["transfer"]]
    if extra:
        lines.extend(["", "| Order | Policy | Wording | A /4 | B /4 | Kept / previously correct | Both colors /4 |",
                      "|---|---|---|---:|---:|---:|---:|"])
        for r in extra:
            for variant in ("swapped", "novel"):
                rows = {k.split("-", 1)[1]: v for k, v in r["transfer"].items()
                        if k.startswith(variant + "-")}
                correct = {k for k, v in rows.items() if v["status"] == "exact"}
                original = {k for k, v in rows.items() if v["original"] == "exact"}
                kept = f"{len(correct & original)}/{len(original)}" if original else "n/a"
                scores = [sum(k.startswith(f + "-") for k in correct) for f in "AB"]
                order = ("idle+" if r["idle_ticks"] else "") + r["order"]
                pairs = r["transfer_contrasts"][variant]
                cells = [order, r["policy"], variant, *scores, kept, len(pairs["both_correct"])]
                lines.append("| " + " | ".join(map(str, cells)) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--paired", action="store_true", help="require matching stock and protected logs")
    parser.add_argument("--table", action="store_true", help="print Markdown tables after validation")
    args = parser.parse_args()
    reports = [load(p) for p in args.logs]
    if args.paired and len(reports) != 2:
        parser.error("--paired requires exactly two logs")
    data = paired(*reports) if args.paired else reports
    print(table(reports) if args.table else json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
