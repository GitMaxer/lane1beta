"""Recompute the evidence tables with Python's standard library. No model import."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import statistics
import struct

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/research/successor_trace"
MODES = {"before_R": "native", "A": "native", "B": "successor",
         "A_weights_successor": "successor", "B_weights_native": "native",
         "B_weights_shift": "successor_shift"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def framed(tag, value):
    return tag + struct.pack(">Q", len(value)) + value


def digest(payload):
    return sha256(b"ziwago.trainer-handoff.data.v1\0" + payload).hexdigest()


def source_digest():
    # Match the trainer's framed dictionary digest, independently of torch.
    package = ROOT / "ziwago"
    pairs = []
    for path in package.rglob("*.py"):
        key = framed(b"s", path.relative_to(package).as_posix().encode())
        value = framed(b"s", sha256(path.read_bytes()).hexdigest().encode())
        pairs.append((sha256(key).digest(), key + value))
    return digest(framed(b"d", struct.pack(">Q", len(pairs))) +
                  b"".join(kv for _, kv in sorted(pairs)))


def fp32_digest(shape, chunks):
    inner = sha256()
    for chunk in chunks:
        inner.update(chunk)
    return digest(framed(b"t", str(("torch.float32", shape)).encode() + b"\0" + inner.digest()))


def dot(a, b):
    return math.fsum(x*y for x,y in zip(a, b, strict=True))


def check_fit(fit, captures, vocab):
    mode = "successor" if fit["stage"] == "B" else "native"
    labels, features = [], []
    require(len(fit["captures"]) == len(set(fit["captures"])), "Duplicate teaching rows")
    for key in fit["captures"]:
        receipt = captures[key, mode if key.startswith("R-") else "native"]
        labels.extend(receipt["labels"])
        features.extend(receipt["features"])
    common = fit["common_column"]
    columns = {int(i): v for i, v in fit["supported_columns"].items()}
    require(fit["labels"] == labels and set(columns) == set(labels), "Wrong fit support")
    require(len(common) == 516 and all(len(c) == 516 for c in columns.values()), "Column width")
    # Check Xᵀ(Xw - y + 1/V) + λw = 0 independently, including the shared
    # unsupported column. The stored solution was rounded to float32.
    require(fit["details"]["ridge"] == 0.1 and fit["details"]["unsupported_collapsed"] is True,
            "Unexpected fit protocol")
    for token, w in [(None, common), *columns.items()]:
        residual = [dot(x, w) - (label == token) + 1/vocab
                    for x, label in zip(features, labels, strict=True)]
        for column, weight in zip(zip(*features, strict=True), w, strict=True):
            require(abs(dot(column, residual) + 0.1*weight) < 1e-6,
                    "Weights do not solve the declared centered Ridge objective")
    def packed_rows():
        for i, value in enumerate(common):
            row = bytearray(struct.pack("<f", value) * vocab)
            for column, vector in columns.items():
                struct.pack_into("<f", row, 4*column, vector[i])
            yield row
    require(fp32_digest((516, vocab), packed_rows()) == fit["projector_sha"], "Projector mismatch")


def check_free(row, case, cfg, mode, eos):
    require(row["query_mode"] == mode and row["native_surface_verified"] is True,
            "Unverified query or surface")
    require(all(row[k] == case[k] for k in ("pair", "split", "family", "target", "assignment", "role")),
            "Case mismatch")
    decisions = row["raw_decisions"]
    require(0 < len(decisions) == len(row["full_rank"]) <= cfg["max_tokens"], "Decision budget")
    committed = []
    silent = 0
    ticks = 0
    for pos, (d, rank) in enumerate(zip(decisions, row["full_rank"], strict=True)):
        require(rank["prefix"] == committed and d["position"] == rank["position"] == pos
                and d["eventful"] == rank["eventful"] and d["vocabulary"] == cfg["vocab"]
                and rank["full_vocabulary_count"] == cfg["vocab"], "Decision mismatch")
        windows = rank["observed_windows"]
        frames = [t for w in windows for t in w["frame_ticks"]]
        require(1 <= len(windows) <= cfg["policy"]["recovery"]+1
                and frames == rank["physical_frame_ticks"]
                and frames == list(range(rank["tick_before"]+1, rank["tick_after"]+1))
                and windows[-1]["frame_ticks"] == rank["frame_ticks"], "Window mismatch")
        ticks += len(frames)
        if d["eventful"]:
            require(d["selected"] == d["argmax"] == rank["winner"] == d["raw_eos"]["winner_token_id"],
                    "Non-greedy output")
            committed.append(d["selected"])
        else:
            require(d["selected"] is None and pos == len(decisions)-1, "Silent token committed")
            silent += 1
    finish = ("no_mesh_event" if silent else
              "learned_eos" if committed and committed[-1] == eos else "token_budget")
    surface = [t for t in committed if t != eos]
    require(committed == row["decision_ids"] and eos not in committed[:-1] and surface == row["surface_ids"]
            and row["finish_reason"] == finish and silent == row["eventless_decisions"]
            and row["observed_distribution_ticks"] == ticks <= row["physical_ticks"]
            and (finish != "token_budget" or len(decisions) == cfg["max_tokens"]), "Rollout mismatch")
    success = committed == [case["target"], eos] and finish == "learned_eos"
    require(success == row["exact_eos"] and (not success or row["observed_output"] == case["color"]),
            "Wrong exact+EOS")
    require(row["immediate_eos"] == (committed == [eos]) and row["swr_consolidated"] is False,
            "Incorrect immediate EOS or unexpected SWR")
    report = row["successor_trace"]
    require((mode == "native" and report is None) or
            (mode != "native" and report and report["shift_values"] == (mode == "successor_shift")),
            "Unexpected trace intervention")
    return success


def cosine(x, y):
    require(len(x) == len(y) == 64, "Unexpected cue width")
    return sum(a*b for a, b in zip(x, y)) / (math.hypot(*x)*math.hypot(*y))


def summarize(rows):
    results = dict(n=len(rows), exact_eos=sum(r["exact_eos"] for r in rows),
                   first_correct=sum(r["decision_ids"][:1] == [r["target"]] for r in rows),
                   finish=dict(Counter(r["finish_reason"] for r in rows)),
                   immediate_eos=sum(r["immediate_eos"] for r in rows),
                   adjacent_repeat=sum(any(a == b for a,b in zip(r["surface_ids"], r["surface_ids"][1:]))
                                       for r in rows),
                   silent_decisions=sum(r["eventless_decisions"] for r in rows),
                   recovery_windows=sum(r["declared_recovery"]["extra_windows_used"] for r in rows),
                   gate=dict(Counter((r["successor_trace"] or {}).get("status", "native") for r in rows)),
                   ticks=sum(r["physical_ticks"] for r in rows))
    if rows[0]["contrast"] == "role":
        groups = defaultdict(dict)
        for r in rows:
            groups[r["pair"]][r["assignment"], r["role"]] = r
        paired = complete = 0
        swapped, queried = [], []
        for g in groups.values():
            require(set(g) == {(0,0), (0,1), (1,0), (1,1)}, "Unbalanced role test")
            complete += all(row["exact_eos"] for row in g.values())
            for i in range(2):
                paired += g[i,0]["exact_eos"] and g[i,1]["exact_eos"]
                swapped.append(cosine(g[0,i]["first_query"], g[1,i]["first_query"]))
                queried.append(cosine(g[i,0]["first_query"], g[i,1]["first_query"]))
        results.update(paired=paired, pairs=2*len(groups), complete=complete, groups=len(groups),
                       swap_cosine=round(statistics.mean(swapped), 6),
                       question_cosine=round(statistics.mean(queried), 6))
    return results


def matrix(seed, stages):
    """Two assignments vertically, two queried objects horizontally per tile."""
    groups = [("R-heldout-0", "R"), ("new-0", "N1"), ("new-1", "N2"),
              ("delay-0", "D1"), ("delay-1", "D2"), ("gap-0", "G1"), ("gap-1", "G2")]
    palette = [("#087562", "+", "точный ответ и EOS"), ("#596a80", "0", "сразу EOS"),
               ("#903b6d", "R", "повтор"), ("#a14b18", "×", "иная ошибка")]
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 318" '
             'width="960" height="318" font-family="Arial, sans-serif" fill="#192638">',
             f'<title>Seed {seed}. Строки каждого блока — перестановки, столбцы — объекты.</title>',
             '<rect width="960" height="318" rx="14" fill="#f3f6f9"/>']

    def label(x, y, value, attrs=""):
        lines.append(f'<text x="{x}" y="{y}" font-size="17" {attrs}>{value}</text>')

    label(26, 34, f"Seed {seed}", 'font-weight="700"')
    for index, (_, title) in enumerate(groups):
        label(209+111*index, 34, title, 'text-anchor="middle" font-weight="700"')
    for arm, name, y in (("A", "A   native", 50), ("B", "B   successor", 151)):
        label(26, y+45, name, 'font-weight="700"')
        for index, (group, _) in enumerate(groups):
            cases = [r for r in stages[arm].values() if r["pair"] == group]
            require(len(cases) == 4, "Missing matrix cell")
            for row in sorted(cases, key=lambda r: (r["assignment"], r["role"])):
                ids = row["surface_ids"]
                repeat = any(a == b for a,b in zip(ids, ids[1:]))
                kind = 0 if row["exact_eos"] else 1 if row["immediate_eos"] else 2 if repeat else 3
                color, mark, _ = palette[kind]
                x = 170 + 111*index + 41*row["role"]
                top = y + 41*row["assignment"]
                lines.append(f'<rect x="{x}" y="{top}" width="37" height="37" rx="6" fill="{color}"/>')
                label(x+18.5, top+24, mark, 'text-anchor="middle" fill="white" font-weight="700"')
    lines.append('<path d="M26 252H934" stroke="#cad4de"/>')
    for x, (color, mark, name) in zip((26,325,535,714), palette):
        lines.append(f'<rect x="{x}" y="271" width="27" height="27" rx="5" fill="{color}"/>')
        label(x+13.5, 290, mark, 'text-anchor="middle" fill="white" font-weight="700"')
        label(x+38, 290, name)
    return "\n".join(lines + ["</svg>", ""])


def audit(path):
    raw = path.read_bytes()
    records = [json.loads(line) for line in raw.splitlines()]
    cfg, owner, *events, end = records
    require([cfg["kind"], owner["kind"], end["kind"]] == ["config","owner","end"], "Incomplete trace")
    require(owner["state"] == end["restored"] and end["release_permitted"] is False, "Rollback")
    require(cfg["source"]["runtime_source_sha256"] == source_digest(), "ziwago source changed")
    for filename, expected in cfg["source"]["files"].items():
        local = (ROOT / filename).resolve()
        require(local.is_relative_to(ROOT) and sha256(local.read_bytes()).hexdigest() == expected,
                f"File changed: {filename}")
    require(cfg["vocab"] == 50257 and owner["eos"] == 50256, "Wrong vocabulary")
    require(cfg["ridge"] == 0.1 and cfg["policy"] == {"recovery": 1, "release": True}
            and cfg["max_tokens"] == 3 and cfg["shape"] == [4,256], "Wrong A/B protocol")
    cases = {c["key"]: c for c in cfg["cases"]}
    require(len(cases) == len(cfg["cases"]) == len({c["prompt"] for c in cases.values()}) == 44,
            "Unexpected or duplicated cases")
    stages = defaultdict(dict)
    captures, fits, restores = {}, {}, {}
    ticks = 0
    csv_buffer = io.StringIO()
    writer = csv.writer(csv_buffer, lineterminator="\n")
    writer.writerow(["stage", "case", "prompt", "expected", "output", "decisions", "finish",
                     "exact_eos", "ticks", "gate"])
    for ev in events:
        kind = ev["kind"]
        if kind == "capture":
            receipt = ev["receipt"]
            key, mode = receipt["key"], ev["mode"]
            require(cases[key]["split"] == receipt["split"] == "train" and
                    (key,mode) not in captures, "Non-train or duplicate capture")
            require([p["target"] for p in receipt["positions"]] == [cases[key]["target"], owner["eos"]],
                    "Teacher label mismatch")
            positions = [p for p in receipt["positions"] if p["eventful"]]
            for label, x, p in zip(ev["labels"], ev["features"], positions, strict=True):
                require(label == p["target"] and fp32_digest((516,), [struct.pack("<516f", *x)])
                        == p["feature_sha256"], "Unbound teaching features")
            captures[key, mode] = ev
            ticks += receipt["physical_ticks"]
        elif kind == "fit":
            stage = ev["stage"]
            require(stage not in fits, "Duplicate fit")
            check_fit(ev, captures, cfg["vocab"])
            fits[stage] = ev
        elif kind == "free":
            stage, r = ev["stage"], ev["row"]
            key = r["case_id"]
            require(key not in stages[stage], "Duplicate answer")
            check_free(r, cases[key], cfg, MODES[stage], owner["eos"])
            stages[stage][key] = r
            ticks += r["physical_ticks"]
            writer.writerow([stage, key, cases[key]["prompt"], cases[key]["color"], r["observed_output"],
                             json.dumps(r["decision_ids"]), r["finish_reason"], r["exact_eos"],
                             r["physical_ticks"], (r["successor_trace"] or {}).get("status", "native")])
        elif kind == "restore":
            stage = ev["stage"]
            require(ev["before"] == ev["after"] and ev["ticks"] == ticks and stage not in restores
                    and ev["non_w"] == owner["non_w"], "Restore mismatch")
            restores[stage] = ev
        else:
            raise ValueError(f"Unknown event {kind}")
    require(ticks == end["ticks"] <= cfg["max_ticks"] and set(stages) == set(MODES), "Coverage")
    require(len(captures) == 16 and len(fits) == 4 and len(restores) == 10, "Incomplete experiment")
    for stage, origin in [("capture_A_native", None), ("capture_B_native", "lexical_A"),
                          ("capture_R_native", "lexical_AB"), ("capture_R_successor", "lexical_AB")]:
        expected_w = owner["anchor"] if origin is None else fits[origin]["projector_sha"]
        require(restores[stage]["projector_sha"] == expected_w, "Wrong capture weights")
    require(fits["A"]["captures"] == fits["B"]["captures"] and
            set(fits["A"]["captures"]) == {k for k,c in cases.items() if c["split"] == "train"}
            and restores["capture_R_native"]["before"] == restores["capture_R_successor"]["before"],
            "Mismatched A/B training")
    metrics = {}
    for stage, values in stages.items():
        fit = "lexical_AB" if stage == "before_R" else stage[0]
        require(restores[stage]["projector_sha"] == fits[fit]["projector_sha"], "Weights changed")
        expected = {k for k,c in cases.items() if stage in ("A","B") or
                    (stage == "before_R" and c["contrast"] == "lexical") or
                    (stage != "before_R" and c["family"] == "R" and c["split"] == "heldout")}
        require(set(values) == expected, "Missing or unexpected free answers")
        panels = defaultdict(list)
        for r in values.values():
            panels[r["family"] + "_" + r["split"]].append(r)
        metrics[stage] = {k: summarize(rows) for k,rows in panels.items()}
    retention = {}
    for stage in ("A","B"):
        prior = {k for k,v in stages["before_R"].items() if v["exact_eos"]}
        retention[stage] = dict(previously_correct=len(prior),
                                retained=sum(stages[stage][k]["exact_eos"] for k in prior))
    summary = dict(seed=cfg["seed"], trace_sha256=sha256(raw).hexdigest(), ticks=ticks,
                   free_answers=sum(map(len, stages.values())), captures=len(captures),
                   silent_teaching_positions=sum(not p["eventful"] for ev in captures.values()
                                                 for p in ev["receipt"]["positions"]),
                   restored=end["restored"], retention=retention, metrics=metrics)
    return {"summary.json": json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)+"\n",
            "answers.csv": csv_buffer.getvalue(), "matrix.svg": matrix(cfg["seed"], stages)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="*")
    parser.add_argument("--write", action="store_true", help="Create derived files in a fresh run")
    args = parser.parse_args()
    directories = args.directories or sorted(REPORT.glob("seed*"))
    require(directories, "No evidence directories")
    for directory in directories:
        outputs = audit(directory / "trace.jsonl")
        for name, value in outputs.items():
            path = directory / name
            if args.write:
                with path.open("x", encoding="utf-8", newline="") as out:
                    out.write(value)
            else:
                require(path.read_bytes() == value.encode(), f"Derived evidence differs: {path}")
        summary = json.loads(outputs["summary.json"])
        print(f"seed {summary['seed']}, {summary['free_answers']} answers, {summary['ticks']} ticks")
        for stage, panels in summary["metrics"].items():
            print(stage, " ".join(f"{key}={r['exact_eos']}/{r['n']}" for key,r in panels.items()))


if __name__ == "__main__":
    main()
