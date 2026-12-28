"""Audit the fixed-W delay experiment. Standard library unless --assets is used."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.probes.audit_successor import (
    check_fit, check_free, dot, require, source_digest, summarize,
)
from tools.probes.audit_successor import REPORT as ORIGINAL

REPORT = ROOT / "reports/research/multiscale_trace"
MODES = {"A": "successor", "B": "multiscale", "C": "multiscale_rotated"}
PINS = {71: "6d83f67373d63579ac1840057c865875e811658a57c91296f2c79ce83734a843",
        83: "a0db812fe4c06cdde4c1f517a72fdd120d5dc1d25b56f96e14f86e2f0a2bd30a"}
PANEL_SHA = "56a25ea4ef66df2153e96416512f7669054243187bfb58d9234d43a87383daab"
BASE = "b49e51ee92cb771fe1301aac6e05915b99a13b26"
CONTROL = {"gap-0", "gap-1", "mixed-42"}
PRIMARY = {"R", "new", "delay", "gap", "distance", "mixed"}
EXPECTED = {"R": 4, "new": 8, "gap": 8, "delay": 8, "distance": 24, "mixed": 16,
            "palette": 4, "limit": 4, "lure": 4, "A": 2, "B": 2}


def reference(cfg):
    raw = (ORIGINAL / f"seed{cfg['seed']}" / "trace.jsonl").read_bytes()
    require(sha256(raw).hexdigest() == PINS[cfg["seed"]] == cfg["reference_sha"],
            "Unexpected training archive")
    rows = [json.loads(line) for line in raw.splitlines()]
    require(rows[0]["assets"] == cfg["assets"] and rows[1]["anchor"] == cfg["anchor"],
            "Historical tokenizer or anchor mismatch")
    fit, = [e for e in rows if e["kind"] == "fit" and e["stage"] == "B"]
    captures = {(r["receipt"]["key"], r["mode"]): r for r in rows if r["kind"] == "capture"}
    check_fit(fit, captures, cfg["vocab"])
    require(fit["projector_sha"] == cfg["projector"], "Historical W changed")
    by_pair = defaultdict(list)
    for c in rows[0]["cases"]:
        if c["split"] == "train" and c["contrast"] == "lexical":
            by_pair[c["pair"]].append(c["prompt"])
    require(cfg["calibration"] == list(by_pair.values()), "Calibration not train-only")
    return ({c["key"]: c for c in rows[0]["cases"] if c["split"] == "heldout"},
            {r["row"]["case_id"]: r["row"] for r in rows if r["kind"] == "free"
             and r["stage"] == "B" and r["row"]["split"] == "heldout"})


def check_panel(cases, historical):
    require(len(cases) == len({c["prompt"] for c in cases.values()}) == 84, "Duplicate stimulus")
    require(Counter(c["family"] for c in cases.values()) == EXPECTED, "Missing panel")
    require({k for k,c in cases.items() if c["old"]} == set(historical), "Historical coverage")
    groups = defaultdict(dict)
    for key, c in cases.items():
        require(c["split"] == "heldout", "Training case in evaluation")
        if c["old"]:
            require(all(c[k] == v for k,v in historical[key].items()), "Historical case changed")
        if c["contrast"] == "lexical":
            require(c["gap"] is None, "Lexical case assigned a delay")
            continue
        x = c["content_ids"]
        pos = x[:-1].index(x[-1])
        require(0 <= c["gap"] <= 8 and x[pos+1+c["gap"]] == c["target"], "Incorrect gap")
        groups[c["pair"]][c["assignment"], c["role"]] = c
    require(len(groups) == 20, "Missing role contrast")
    for g in groups.values():
        require(set(g) == {(0,0),(0,1),(1,0),(1,1)}, "Missing permutation")
        for i in range(2):
            left, right = g[i,0], g[i,1]
            require(left["content_ids"][:-1] == right["content_ids"][:-1]
                    and left["content_ids"][-1] != right["content_ids"][-1]
                    and left["target"] != right["target"]
                    and left["target"] == g[1-i,1]["target"], "Unpaired question or swap")
            a, b = g[0,i], g[1,i]
            require(Counter(a["content_ids"]) == Counter(b["content_ids"])
                    and a["gap"] == b["gap"], "Swap changed token inventory or distance")


def check_selection(trace, case, stage):
    n = len(case["content_ids"])
    require(trace["content_count"] == n <= 64 and trace["truncated"] == 0, "Stream mismatch")
    if stage == "A":
        require(trace["writes"] == n-2 and "scales" not in trace, "Wrong baseline")
        return 1 if trace["status"] == "recalled" else None
    scales = trace["scales"]
    require(len(scales) == min(8,n-2) and trace["rotated"] is (stage == "C")
            and trace["rank"] == 2, "Unexpected scale bank")
    chosen = None
    for lag, item in enumerate(scales, 1):
        require(item["lag"] == lag and item["writes"] == n-lag-1, "Invalid delay alignment")
        f, strength, energy = item["familiarity"], item["coherence"], item["energy"]
        require(math.isfinite(f) and math.isfinite(strength), "Invalid activation")
        expected = "unfamiliar" if f < 0.90 else "weak_read" if strength < 0.85 else "recalled"
        require(item["status"] == expected, "Gate status mismatch")
        if expected != "recalled":
            require(energy is None, "Unauthorised scale vote")
        else:
            require(0 <= energy <= 1+1e-8, "Invalid subspace energy")
            if chosen is None and energy >= 0.25:
                chosen = lag
    require(trace["selection"] == ("contrast" if chosen else "fallback"), "Wrong selection rule")
    if chosen is None and scales[0]["status"] == "recalled":
        chosen = 1
    require(chosen == trace["selected_lag"], "Selected lag differs from scale evidence")
    return chosen


def metrics(values, cases, lags):
    panels, distances = defaultdict(list), defaultdict(list)
    for k,r in values.items():
        case = cases[k]
        panels[case["family"]].append(r)
        if case["contrast"] == "role":
            panels["all_roles"].append(r)
        if case["family"] in PRIMARY:
            panels["in_range"].append(r)
            distances[case["gap"]].append(k)
    result = {k: summarize(rows) for k,rows in panels.items()}
    result["by_gap"] = {str(gap): {
        "n": len(keys), "exact_eos": sum(values[k]["exact_eos"] for k in keys),
        "correct_lag": sum(lags[k] == gap+1 for k in keys),
        "immediate_eos": sum(values[k]["immediate_eos"] for k in keys)}
        for gap,keys in sorted(distances.items())}
    return result


def plot(summary):
    """Show both sample size and accuracy, including the first over-limit gap."""
    def text(x, y, value, size=16, color="#183349", align="middle"):
        elements.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
                        f'fill="{color}">{value}</text>')

    elements = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="334" '
                'viewBox="0 0 1000 334" font-family="Arial,sans-serif">',
                '<title>Точный ответ и EOS в зависимости от числа вставок</title>',
                '<rect width="1000" height="334" rx="14" fill="#f3f6f9"/>',
                '<rect x="868" y="62" width="110" height="246" rx="10" fill="#f4e7de"/>']
    text(32, 38, f"Seed {summary['seed']}   /   Точный цвет + EOS", 21, align="start")
    text(605, 38, "A   Один шаг", 17, "#566986")
    text(822, 38, "B   Восемь задержек", 17, "#007861")
    for pct in (100, 50, 0):
        y = 201-pct
        elements.append(f'<path d="M75 {y}H965" stroke="#c4d2de"/>')
        text(63, y+5, f"{pct}%", 14, align="end")
    for i in range(9):
        x = 119+100*i
        text(x, 83, str(i), 18)
        for stage, dx, color, y in (("A",-15,"#566986",237), ("B",15,"#007861",264)):
            metrics = summary["metrics"][stage]
            group = metrics["by_gap"][str(i)] if i < 8 else metrics["limit"]
            n, good = group["n"], group["exact_eos"]
            h = max(2, round(100*good/n, 2))
            elements.append(f'<rect x="{x+dx-12}" y="{201-h}" width="24" height="{h}" '
                            f'rx="2" fill="{color}"/>')
            text(x, y, f"{good}/{n}", 16, color)
    text(47, 237, "A", 16, "#566986")
    text(47, 264, "B", 16, "#007861")
    text(35, 305, "Вставки между объектом и цветом после фильтрации BPE", 16, align="start")
    text(922, 294, "за окном", 15, "#874a20")
    return "\n".join(elements+["</svg>", ""])


def audit(directory, assets=None):
    raw = (directory / "trace.jsonl").read_bytes()
    cfg, *events, end = [json.loads(line) for line in raw.splitlines()]
    require(cfg["kind"] == "config" and end["kind"] == "end" and end["restored"] == cfg["initial"]
            and end["release_permitted"] is False, "Trace incomplete or rollback failed")
    require(cfg["base"] == BASE and cfg["seed"] in PINS and cfg["max_ticks"] == 3000
            and cfg["max_seconds"] == 1200
            and end["swr_skipped_reason"] == "read_only_free_generation_no_sleep_requested",
            "Wrong run identity or budget")
    files = {"tools/limited_run.py", "tools/probes/multiscale_ab.py",
             "tools/probes/native_full_vocab_retention.py", "tools/probes/successor_ab.py"}
    files.update(p.relative_to(ROOT).as_posix()
                 for p in (ROOT / "ziwago/cognition/language/assets").glob("*.json"))
    require(files == set(cfg["source"]["files"]), "Source inventory mismatch")
    for name, signature in cfg["source"]["files"].items():
        local = (ROOT/name).resolve()
        require(local.is_relative_to(ROOT) and sha256(local.read_bytes()).hexdigest() == signature,
                f"Source changed: {name}")
    require(cfg["shape"] == [4,256] and cfg["vocab"] == 50257 and cfg["eos"] == 50256
            and cfg["threads"] == 1 and cfg["max_tokens"] == 3 and cfg["max_lag"] == 8
            and cfg["min_energy"] == 0.25 and cfg["policy"] == {"release": True, "recovery": 1},
            "Unexpected protocol")
    a,b = cfg["basis"]
    require(len(a) == len(b) == 64 and abs(dot(a,b)) < 1e-8 and
            max(abs(dot(v,v)-1) for v in (a,b)) < 1e-8, "Invalid basis")
    historical, baseline = reference(cfg)
    cases = {c["key"]:c for c in cfg["cases"]}
    require(len(cases) == len(cfg["cases"]), "Duplicate case key")
    check_panel(cases, historical)
    encoded = json.dumps(cfg["cases"], sort_keys=True, separators=(",", ":")).encode()
    require(sha256(encoded).hexdigest() == PANEL_SHA, "Test panel differs between runs")
    values, lags, restored = defaultdict(dict), defaultdict(dict), []
    ticks = 0
    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(["stage","case","family","gap","selected_lag","prompt","expected","output",
                     "decision_ids","finish","exact_eos","ticks","gate"])
    for ev in events:
        stage = ev["stage"]
        require(len(restored) < len(MODES) and stage == list(MODES)[len(restored)],
                "Unexpected stage order")
        if ev["kind"] == "restore":
            require(ev["ticks"] == ticks and ev["state"] == cfg["fixed"]
                    and ev["projector"] == cfg["projector"], "Weights, state or tick count changed")
            restored.append(stage)
            continue
        require(ev["kind"] == "free", "Unexpected record")
        r = ev["row"]
        k = r["case_id"]
        require(k not in values[stage], "Duplicate answer")
        case = cases[k]
        check_free(r, case, cfg, MODES[stage], cfg["eos"])
        if stage == "A" and k in baseline:
            require(r == baseline[k], "Historical native run changed")
        trace = r["successor_trace"]
        lag = check_selection(trace, case, stage)
        values[stage][k], lags[stage][k] = r, lag
        ticks += r["physical_ticks"]
        writer.writerow([stage,k,case["family"],case["gap"],lag,case["prompt"],case["color"],
                         r["observed_output"],json.dumps(r["decision_ids"]),r["finish_reason"],
                         r["exact_eos"],r["physical_ticks"],trace.get("selection",trace["status"])])
    require(restored == list(MODES) and end["ticks"] == ticks <= cfg["max_ticks"], "Missing rollback")
    require(set(values["A"]) == set(values["B"]) == set(cases) and
            set(values["C"]) == {k for k,c in cases.items() if c["pair"] in CONTROL}, "Incomplete A/B")
    for k in cases:
        x, y = values["A"][k], values["B"][k]
        steps = y["successor_trace"]["scales"]
        require(all(steps[0][field] == x["successor_trace"][field] for field in
                    ("familiarity", "coherence", "writes", "status")), "First scale changed")
        if k in values["C"]:
            rotated = values["C"][k]["successor_trace"]["scales"]
            require(all({**u, "energy": None} == {**v, "energy": None}
                        for u,v in zip(steps, rotated, strict=True)), "Rotation changed memory")
        if lags["B"][k] in (None,1):
            require(x["first_query"] == y["first_query"] and x["decision_ids"] == y["decision_ids"]
                    and x["observed_receipt_sha256"] == y["observed_receipt_sha256"], "Lag-one drift")
    # Diagnose corrupted records even when auditing from a newer checkout.
    require(cfg["source"]["runtime_source_sha256"] == source_digest(), "Runtime source changed")
    if assets:
        replay(cfg, cases, values, assets)
    results = {m: metrics(data, cases, lags[m]) for m,data in values.items()}
    results["B_control_subset"] = summarize([values["B"][k] for k in values["C"]])
    summary = dict(seed=cfg["seed"], trace_sha256=sha256(raw).hexdigest(), ticks=ticks,
                   free_answers=sum(map(len, values.values())), metrics=results,
                   projector_sha=cfg["projector"], restored=end["restored"],
                   historical_equal=len(baseline), calibration_pairs=len(cfg["calibration"]))
    return {"summary.json": json.dumps(summary, indent=2, allow_nan=False, sort_keys=True)+"\n",
            "answers.csv": table.getvalue(), "distance.svg": plot(summary)}


def replay(cfg, cases, values, assets):
    """Retokenize, rebuild the sensory contrast and check via dual ridge solves.

    This path never imports or calls the online recall operator.
    """
    import torch
    import torch.nn.functional as F
    from ziwago.app.tokenizer import _init_bpe_worker
    from ziwago.core.sdr import CompositionalVSABPEEncoder
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    from ziwago.organism.trainer_handoff import data_sha256

    torch.set_num_threads(1)
    directory = assets / "data/gpt2"
    for name in ("vocab.json", "merges.txt"):
        require(sha256((directory/name).read_bytes()).hexdigest() == cfg["assets"][name], "BPE asset")
    paths = (str(directory/"vocab.json"), str(directory/"merges.txt"))
    _init_bpe_worker(*paths)
    encoder = CompositionalVSABPEEncoder(*paths, seed=cfg["seed"])

    class Sensory:
        _id_to_token_raw = encoder.id_to_token
        CONTENT_STOP = Flat.CONTENT_STOP
        encode_text, decode_tokens = Flat.encode_text, Flat.decode_tokens
        decode_token, clause_content_ids = Flat.decode_token, Flat.clause_content_ids

    reader = Sensory()
    vectors = {}

    def vec(i):
        if i not in vectors:
            vectors[i] = F.normalize(encoder.project_token_to_cortex(i).double(), dim=0)
        return vectors[i]

    diffs = []
    for left, right in cfg["calibration"]:
        for i,j in zip(reader.encode_text(left), reader.encode_text(right), strict=True):
            if i != j:
                diffs.append(vec(i)-vec(j))
    # Orthonormalization via Gram-Schmidt instead of the fitting operator's SVD.
    basis = []
    for d in diffs:
        for unit in basis:
            d = d - unit*(unit @ d)
        if d.norm() > 1e-8:
            basis.append(d/d.norm())
    axes = torch.stack(basis)
    fitted = torch.tensor(cfg["basis"], dtype=torch.float64)
    require(data_sha256(fitted) == cfg["basis_sha"] and
            torch.allclose(axes.T @ axes, fitted.T @ fitted, atol=1e-9, rtol=1e-9),
            "Calibration projector is not explained by training stimuli")
    forecasts = {}
    checks = 0
    for key,c in cases.items():
        content = reader.clause_content_ids(reader.encode_text(c["prompt"]))
        require(content == c["content_ids"] and reader.encode_text(c["color"]) == [c["target"]],
                "BPE content drift")
        x = torch.stack([vec(i) for i in content])
        for stage, rows in values.items():
            if key not in rows:
                continue
            row = rows[key]
            require(reader.decode_tokens(row["surface_ids"]).strip() == row["observed_output"],
                    "Output bytes disagree with surface tokens")
            trace = row["successor_trace"]
            for lag, step in enumerate(trace.get("scales", [trace]), 1):
                keys, targets = x[:-(lag+1)], x[lag:-1]
                gram = keys @ keys.T
                gram.diagonal().add_(0.01)
                q = keys @ x[-1]
                alpha = torch.linalg.solve(gram, q)
                predicted = targets.T @ alpha
                require(abs(float(q @ alpha)-step["familiarity"]) < 1e-8 and
                        abs(float(predicted.norm())-step["coherence"]) < 1e-8, "Dual solve mismatch")
                if step.get("energy") is not None:
                    v = F.normalize(F.normalize(predicted, dim=0).float().double(), dim=0)
                    forecasts[stage, key, lag] = v
                    projection = axes.roll(1, dims=1) if stage == "C" else axes
                    energy = float((projection @ v).square().sum())
                    require(abs(energy-step["energy"]) < 1e-7, "Scale energy mismatch")
                checks += 1
    print(f"seed {cfg['seed']}: {checks} independent delay solves")
    return reader, vec, forecasts


def compare_distances(tables):
    """Pool paired trials by measured gap, including lures and palette transfer."""
    counts = defaultdict(Counter)
    for table in tables:
        answers = {(r["case"], r["stage"]): r for r in csv.DictReader(io.StringIO(table))}
        for (case, stage), a in answers.items():
            if stage != "A" or not a["gap"]:
                continue
            b = answers[case, "B"]
            gap = int(a["gap"])
            hit_a, hit_b = a["exact_eos"] == "True", b["exact_eos"] == "True"
            counts[gap].update(n=1, A=hit_a, B=hit_b, correct_lag=b["selected_lag"] == str(gap+1),
                               gained=hit_b and not hit_a, lost=hit_a and not hit_b)
    return dict(sorted(counts.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="*")
    parser.add_argument("--assets", type=Path, help="Optional BPE root for independent sensory replay")
    parser.add_argument("--write", action="store_true", help="Create derived files in a fresh run")
    args = parser.parse_args()
    directories = args.directories or [REPORT / f"seed{s}" for s in PINS]
    require(directories, "No evidence directories")
    tables = []
    for directory in directories:
        artifacts = audit(directory, args.assets)
        tables.append(artifacts["answers.csv"])
        summary = json.loads(artifacts["summary.json"])
        if not args.directories:
            require(directory.name == f"seed{summary['seed']}", "Wrong seed directory")
        for name,value in artifacts.items():
            path = directory/name
            if args.write:
                with path.open("x", encoding="utf-8", newline="") as out:
                    out.write(value)
            else:
                require(path.read_bytes() == value.encode(), f"Derived evidence changed: {path}")
        print(f"seed {summary['seed']}: {summary['free_answers']} answers, {summary['ticks']} ticks")
        for stage in MODES:
            print(stage, " ".join(f"{key}={r['exact_eos']}/{r['n']}" for key,r in
                                  summary["metrics"][stage].items() if key != "by_gap"))

    combined = compare_distances(tables)
    print("All roles, including stress tests")
    print("gap n A B correct_lag_B gained lost")
    for gap, counts in [*combined.items(), ("all", sum(combined.values(), Counter()))]:
        print(gap, *(counts[k] for k in ("n", "A", "B", "correct_lag", "gained", "lost")))


if __name__ == "__main__":
    main()
