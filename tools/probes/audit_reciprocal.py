"""Verify reciprocal association logs and derive evidence without running Flat."""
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
from tools.probes import audit_multiscale as prior
from tools.probes.audit_successor import check_free, dot, require, source_digest, summarize

REPORT = ROOT / "reports/research/reciprocal_binding"
BASE = "5eddb86253ddbf0c96b27a43aa41c9a832975a16"
ARCHIVES = {71: "fb40d49e860c7b45291295633fcc89a3bf6388af643add232ea1096cd27d18ec",
            83: "c46c7534520a99efe6c9c11269c4221e73bb40d53f56d8fdeaedff2d57f3fceb"}
PANEL = "6f70d526861b979f64f3eadcda75154df1348211946b5ea2bc885e2122e289b0"
MODES = {"A": "multiscale", "B": "reciprocal", "C": "reciprocal_shift", "D": "reciprocal_past"}
INTERVENTION = {"B": "none", "C": "shift", "D": "past_only"}
CONTROL = {"lure-00", "before-1", "double-0"}
DISTRACTORS = {"lure", "before", "fixed", "double", "after", "order"}


def reference(cfg):
    """Pin the training archive, head calibration and previous B for each seed."""
    prior.reference(cfg)
    seed = cfg["seed"]
    path = prior.ORIGINAL / f"seed{seed}" / "trace.jsonl"
    training = json.loads(path.read_bytes().splitlines()[0])["cases"]
    heads = [c["prompt"] for c in training if c["split"] == "train" and c["contrast"] == "role"]
    require(heads == cfg["head_prompts"] and len(heads) == 4, "Head calibration not train-only")
    raw = (prior.REPORT / f"seed{seed}" / "trace.jsonl").read_bytes()
    require(sha256(raw).hexdigest() == ARCHIVES[seed], "Historical control changed")
    old, *events = [json.loads(line) for line in raw.splitlines()]
    require(all(old[k] == cfg[k] for k in ("projector", "basis", "basis_sha", "anchor", "assets")),
            "Different projector or basis")
    old_cases = {c["key"]: c for c in old["cases"]}
    cases = {c["key"]: c for c in cfg["cases"]}
    encoded = json.dumps(cfg["cases"], sort_keys=True, separators=(",", ":")).encode()
    require(sha256(encoded).hexdigest() == PANEL, "Panel changed")
    require(len(cases) == len({c["prompt"] for c in cases.values()}) == 64, "Duplicate case")
    groups = defaultdict(dict)
    for k,c in cases.items():
        require(c["split"] == "heldout" and c["archived"] == (k in old_cases), "Panel split")
        if c["archived"]:
            require(all(c[name] == value for name,value in old_cases[k].items()), "Archive drift")
        if c["contrast"] == "lexical":
            continue
        x = c["content_ids"]
        require(x[:-1].count(x[-1]) == 1 and x[x.index(x[-1])+1+c["gap"]] == c["target"],
                "Wrong target position")
        groups[c["pair"]][c["assignment"], c["role"]] = c
    require(len(groups) == 15, "Missing role contrast")
    for g in groups.values():
        require(set(g) == {(0,0), (0,1), (1,0), (1,1)}, "Incomplete swap")
        for i in range(2):
            left, right = g[i,0], g[i,1]
            require(left["content_ids"][:-1] == right["content_ids"][:-1]
                    and left["content_ids"][-1] != right["content_ids"][-1]
                    and left["target"] != right["target"]
                    and left["target"] == g[1-i,1]["target"], "Unpaired question")
            a, b = g[0,i], g[1,i]
            require(Counter(a["raw_ids"]) == Counter(b["raw_ids"]) and a["gap"] == b["gap"],
                    "Changed inventory or gap")
    baseline = {e["row"]["case_id"]: e["row"] for e in events if e["kind"] == "free"
                and e["stage"] == "B" and e["row"]["case_id"] in cases}
    require(len(baseline) == 32, "Archive coverage")
    return cases, baseline


def probabilities(heads, joined, pos, stage):
    """Reconstruct reverse competition in scalar arithmetic."""
    scores = {i: 12*heads[i]-(pos-i-1) for i in range(max(0, pos-8), pos)}
    if stage != "D" and joined[pos]:
        scores[pos+1] = 14*(1-heads[pos-1])
    weights = {i: math.exp(s) for i,s in scores.items()}
    z = math.fsum(weights.values())
    return {i: w/z for i,w in weights.items()}


def check_reverse(trace, forward, case, stage):
    rev = trace["reverse"]
    heads, joined = rev["heads"], rev["joined"]
    x, raw = case["content_ids"], case["raw_ids"]
    pos = [i for i,t in enumerate(raw) if t in set(x)]
    require([raw[i] for i in pos] == x and len(heads) == len(x)-1 and heads[-1] == 0
            and all(0 <= h <= 1 for h in heads), "Head profile")
    require(joined == [b == a+1 for a,b in zip(pos[:-2], pos[1:-1], strict=True)]+[False],
            "Contact differs from raw positions")
    require(rev["intervention"] == INTERVENTION[stage] and rev["before"] == forward["selected_lag"]
            and all(trace[k] == forward[k] for k in
                    ("scales","content_count","truncated","rotated","rank","shift_values")),
            "Forward path or intervention changed")
    locations = [i for i,t in enumerate(x[:-1]) if t == x[-1]]
    require(locations == rev["addresses"] and len(locations) <= 1, "Key mismatch")
    eligible = [s["lag"] for s in forward["scales"] if locations
                and s["energy"] is not None and s["energy"] >= 0.25
                and locations[0]+s["lag"] < len(x)-1]
    require([v["lag"] for v in rev["votes"]] == eligible, "Missing competing occurrence")
    selected = None
    for v in rev["votes"]:
        p = probabilities(heads, joined, locations[0]+v["lag"], stage)
        require(v["owner"] == max(p, key=p.get) and abs(max(p.values())-v["mass"]) < 1e-10,
                "Wrong winning owner or mass")
        require(abs(v["alignment"]) <= 1+1e-7 and abs(v["similarity"]) <= 1+1e-7
                and abs(max(0., v["alignment"])*v["similarity"]-v["cycle"]) < 1e-10,
                "Invalid cycle")
        if selected is None and v["cycle"] >= 0.80:
            selected = v["lag"]
    if selected is None:
        reason = "no_cycle" if locations else "missing_key"
        selected, rule = forward["selected_lag"], forward["selection"]
    else:
        reason = "confirmed" if selected == rev["before"] else "reassigned"
        rule = "reciprocal"
    require(trace["selected_lag"] == selected and trace["selection"] == rule
            and reason == rev["reason"], "Incorrect cycle choice")


def replay(cfg, cases, values, assets):
    """Rebuild the raw BPE links and signed return from sensory vectors."""
    import torch
    import torch.nn.functional as F
    from ziwago.organism.trainer_handoff import data_sha256

    # Forward scale traces are required to be identical across all arms.
    reader, vec, forecasts = prior.replay(cfg, cases, {"A": values["A"]}, assets)
    samples = []
    for prompt in cfg["head_prompts"]:
        ids = reader.encode_text(prompt)
        key = reader.clause_content_ids(ids)[-1]
        hits = [i for i,t in enumerate(ids) if t == key]
        require(len(hits) == 2 and hits[0]+1 < hits[1], "Ambiguous calibration key")
        samples.append(vec(ids[hits[0]+1]))
    unit = F.normalize(torch.stack(samples).sum(0), dim=0)
    context = torch.tensor(cfg["context"], dtype=torch.float64)
    require(data_sha256(context) == cfg["context_sha"]
            and torch.allclose(unit, context, atol=1e-10, rtol=0), "Unexplained head context")
    checks = 0
    for key,c in cases.items():
        raw = reader.encode_text(c["prompt"])
        require(raw == c["raw_ids"], "Raw token mismatch")
        indexes = [i for i,t in enumerate(raw) if reader.clause_content_ids([t])]
        x = [vec(raw[i]) for i in indexes]
        cue, prefix = x[-1], x[:-1]
        addresses = [i for i,v in enumerate(prefix) if float(cue @ v) >= 0.90]
        head = [max(0., float(unit @ vec(raw[i+1])))**2 for i in indexes[:-2]]+[0.]
        for stage in INTERVENTION:
            if stage not in values or key not in values[stage]:
                continue
            row = values[stage][key]
            require(reader.decode_tokens(row["surface_ids"]).strip() == row["observed_output"],
                    "Surface token drift")
            rev = row["successor_trace"]["reverse"]
            require(rev["addresses"] == addresses
                    and max(abs(a-b) for a,b in zip(rev["heads"], head, strict=True)) < 1e-9,
                    "Unexpected context score or cue")
            for v in rev["votes"]:
                j = addresses[0]+v["lag"]
                weights = probabilities(head, rev["joined"], j, stage)
                # Take dot products before averaging, unlike the online implementation.
                sim = math.fsum(w*float(cue @ prefix[i-int(stage == "C")]) for i,w in weights.items())
                aligned = float(forecasts["A",key,v["lag"]] @ x[j])
                require(abs(sim-v["similarity"]) < 1e-8 and abs(aligned-v["alignment"]) < 1e-7,
                        "Reverse sensory replay mismatch")
                checks += 1
    print(f"seed {cfg['seed']}: {checks} independent return checks")
    return reader, vec


def metrics(rows, cases):
    groups = defaultdict(list)
    for k,r in rows.items():
        c = cases[k]
        if c["contrast"] == "lexical":
            groups["lexical"].append(r)
            continue
        groups[c["family"]].append(r)
        groups["all_roles"].append(r)
        if c["family"] in DISTRACTORS | {"negative", "nested"}:
            groups["all_conflicts"].append(r)
        if c["family"] in DISTRACTORS:
            groups["distractors"].append(r)
        if c["family"] in DISTRACTORS - {"lure"}:
            groups["new_distractors"].append(r)
        if c["pair"] in CONTROL:
            groups["controls"].append(r)
    result = {}
    for family, members in groups.items():
        summary = summarize(members)
        if family != "lexical":
            summary["right_occurrence"] = sum(
                r["successor_trace"]["selected_lag"] == cases[r["case_id"]]["gap"]+1
                for r in members)
        result[family] = summary
    return result


def chart(summary):
    panels = [("lure","Скамья"), ("before","Чужой цвет раньше"),
              ("fixed","Один цвет лампы"), ("double","Два отвлечения"),
              ("after","Чужой цвет позже"), ("order","Смешанный порядок"),
              ("gap","Слово clearly"), ("negative","Отрицание"),
              ("nested","Вложенная связь"), ("palette","Вторая палитра"),
              ("limit","За окном памяти")]
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="950" height="590" '
             'viewBox="0 0 950 590" font-family="Arial, sans-serif">',
             '<title>Точный ответ с EOS при одинаковых весах</title>',
             '<rect width="950" height="590" fill="#f3f6f9" rx="14"/>']

    def label(x,y,value,size=17,fill="#183349"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}">{value}</text>')

    label(26,35,f"Seed {summary['seed']}   /   Цвет и самостоятельный EOS",22)
    label(290,73,"A   Прямое чтение",18,"#506481")
    label(605,73,"B   Двунаправленная проверка",18,"#007764")
    for idx,(key,name) in enumerate(panels):
        top = 94+42*idx
        label(26,top+17,name)
        for stage,x,color in (("A",290,"#506481"), ("B",605,"#007764")):
            m = summary["metrics"][stage][key]
            n, good = m["n"], m["exact_eos"]
            for width,paint in ((196, "#dce4ec"),(196*good/n, color)):
                parts.append(f'<rect x="{x}" y="{top}" width="{width}" height="20" '
                             f'fill="{paint}" rx="3"/>')
            label(x+210,top+17,f"{good}/{n}",17,color)
    label(26,569,"Показаны 13 из 15 групп. Полная таблица включает также R и смешанные расстояния.",15)
    return "\n".join(parts+["</svg>", ""])


def audit(directory, assets=None):
    raw = (directory/"trace.jsonl").read_bytes()
    cfg, *events, end = [json.loads(line) for line in raw.splitlines()]
    require(cfg["kind"] == "config" and cfg["base"] == BASE and cfg["seed"] in ARCHIVES
            and end["kind"] == "end" and end["restored"] == cfg["initial"]
            and end["release_permitted"] is False
            and end["swr_skipped_reason"] == "read_only_free_generation_no_sleep_requested",
            "Wrong identity or incomplete rollback")
    require(cfg["shape"] == [4,256] and cfg["threads"] == 1 and cfg["vocab"] == 50257
            and cfg["eos"] == 50256 and cfg["max_tokens"] == 3 and cfg["max_ticks"] == 3000
            and cfg["max_seconds"] == 1200 and cfg["policy"] == dict(release=True, recovery=1)
            and cfg["params"] == dict(head=12, contact=14, cycle=.8, key=.9, lag=8, energy=.25),
            "Protocol changed")
    files = {"tools/limited_run.py", "tools/probes/native_full_vocab_retention.py",
             "tools/probes/successor_ab.py", "tools/probes/multiscale_ab.py",
             "tools/probes/reciprocal_ab.py"}
    files.update(p.relative_to(ROOT).as_posix()
                 for p in (ROOT/"ziwago/cognition/language/assets").glob("*.json"))
    require(files == set(cfg["source"]["files"]), "Source inventory")
    for name in files:
        require(sha256((ROOT/name).read_bytes()).hexdigest() == cfg["source"]["files"][name],
                f"Changed source {name}")
    require(len(cfg["context"]) == 64 and abs(dot(cfg["context"], cfg["context"])-1) < 1e-8,
            "Invalid head context")
    cases, baseline = reference(cfg)
    records, restored, ticks = defaultdict(dict), [], 0
    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(["stage","case","family","prompt","expected","output","decision_ids",
                     "finish","exact_eos","target_lag","forward_lag","selected_lag",
                     "outcome","cycles_by_lag","ticks"])
    for ev in events:
        m = ev["stage"]
        require(len(restored) < 4 and m == list(MODES)[len(restored)], "Stage order")
        if ev["kind"] == "restore":
            require(ev["state"] == cfg["fixed"] and ev["projector"] == cfg["projector"]
                    and ev["ticks"] == ticks, "State, projector or tick drift")
            restored.append(m)
            continue
        require(ev["kind"] == "free", "Unexpected record")
        r = ev["row"]
        k = r["case_id"]
        require(k in cases and k not in records[m], "Unknown or repeated question")
        c = cases[k]
        check_free(r, c, cfg, MODES[m], cfg["eos"])
        t = r["successor_trace"]
        if m == "A":
            require("reverse" not in t, "Baseline uses reverse memory")
            prior.check_selection(t, c, "B")
            if k in baseline:
                require(r == baseline[k], "Historical answer differs")
        else:
            require(k in records["A"], "Missing forward record")
            a = records["A"][k]
            check_reverse(t, a["successor_trace"], c, m)
            if t["selected_lag"] == a["successor_trace"]["selected_lag"]:
                require(all(r[field] == a[field] for field in
                            ("first_query","decision_ids","observed_receipt_sha256")),
                        "Unchanged read changed decoder")
            if m in ("C", "D"):
                ref = records["B"][k]["successor_trace"]["reverse"]
                require(all(t["reverse"][field] == ref[field] for field in
                            ("heads","joined","addresses","before")), "Intervention drift")
                for u,v in zip(t["reverse"]["votes"], ref["votes"], strict=True):
                    require(u["alignment"] == v["alignment"] and (m != "C" or
                            (u["mass"], u["owner"]) == (v["mass"], v["owner"])),
                            "Different forward vector or shifted probability")
        ticks += r["physical_ticks"]
        records[m][k] = r
        rev = t.get("reverse", {})
        cycles = " ".join(f"{v['lag']}={v['cycle']:.5f}" for v in rev.get("votes", []))
        writer.writerow([m,k,c["family"],c["prompt"],c["color"],r["observed_output"],
                         json.dumps(r["decision_ids"]),r["finish_reason"],r["exact_eos"],
                         c["gap"]+1 if c["gap"] is not None else None,
                         rev.get("before", t["selected_lag"]),t["selected_lag"],
                         rev.get("reason", t["selection"]),cycles,r["physical_ticks"]])
    controls = {k for k,c in cases.items() if c["pair"] in CONTROL}
    require(restored == list(MODES) and end["ticks"] == ticks <= cfg["max_ticks"]
            and set(records["A"]) == set(records["B"]) == set(cases)
            and set(records["C"]) == set(records["D"]) == controls, "Missing comparison or rollback")
    require(cfg["source"]["runtime_source_sha256"] == source_digest(), "Runtime source changed")
    if assets:
        replay(cfg, cases, records, assets)
    pairs = Counter()
    for k,c in cases.items():
        if c["contrast"] == "role":
            a, b = [records[m][k]["exact_eos"] for m in "AB"]
            pairs[("both" if a else "gained") if b else ("lost" if a else "neither")] += 1
    summary = dict(seed=cfg["seed"], trace_sha256=sha256(raw).hexdigest(),
                   free_answers=sum(map(len,records.values())), ticks=ticks,
                   paired={k:pairs[k] for k in ("both","gained","lost","neither")},
                   metrics={m:metrics(rows, cases) for m,rows in records.items()},
                   historical_equal=len(baseline), projector_sha=cfg["projector"],
                   restored=end["restored"], context_sha=cfg["context_sha"])
    return {"summary.json": json.dumps(summary, indent=2, allow_nan=False, sort_keys=True)+"\n",
            "answers.csv": table.getvalue(), "binding.svg": chart(summary)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="*")
    parser.add_argument("--assets", type=Path, help="Retokenize, solve forward ridge and verify returns")
    parser.add_argument("--write", action="store_true", help="Create fresh derived evidence")
    args = parser.parse_args()
    for directory in args.directories or [REPORT/f"seed{s}" for s in ARCHIVES]:
        files = audit(directory, args.assets)
        data = json.loads(files["summary.json"])
        if not args.directories:
            require(directory.name == f"seed{data['seed']}", "Seed directory mismatch")
        for name, value in files.items():
            dest = directory/name
            if args.write:
                with dest.open("x", encoding="utf-8", newline="") as out:
                    out.write(value)
            else:
                require(dest.read_bytes() == value.encode(), f"Derived evidence drift {dest}")
        print(f"seed {data['seed']}: {data['free_answers']} answers, {data['ticks']} ticks")
        for mode,groups in data["metrics"].items():
            print(mode, " ".join(f"{k}={r['exact_eos']}/{r['n']}" for k,r in groups.items()))
        print("Paired", data["paired"])


if __name__ == "__main__":
    main()
