"""Audit signed, scoped associations. Default checks need only Python 3.11+."""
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
from tools.probes import audit_reciprocal as prev
from tools.probes.audit_successor import check_free, require, source_digest, summarize

REPORT = ROOT / "reports/research/signed_binding"
BASE = "ca681ad1ef3668cc7cce9007b097f15ae918ed7f"
ARCHIVES = {71: "813f19266691965a963cd369fb6c6f9154735f13b5eeecd297c3691d57a9da03",
            83: "280c44cbc34ce50abbeec5e1e105090c5e6cfce1963726657aadb4e328a83dd7"}
PANEL = "beb5d4681aaa609a5ececae162ddc32de9aa86614da407c502f4ca97000c602e"
MODES = {"A": "reciprocal", "B": "signed", "C": "signed_unsigned",
         "D": "signed_flat", "E": "signed_erase"}
INTERVENTION = {"B": "none", "C": "unsigned", "D": "flat", "E": "erase"}
CROSS = {"negative", "nested", "cancel", "joint"}
ERASE = {"negative", "cancel"}
CHALLENGE = {"negative", "nested", "delayed", "trailing", "cancel", "idiom",
             "child", "comma", "joint", "deep"}
# Independent annotations in content coordinates. Only the auditor sees
# these. The idiom is explicitly outside the operator's literal grammar.
NEGATED = {"negative": {1,5}, "delayed": {3,9}, "trailing": {2,5},
           "cancel": {3,7}, "joint": {3,5}}
FRAMES = {"nested": {3: (2,1), 9: (8,1)}, "child": {3: (2,1)},
          "comma": {4: (2,1)}, "joint": {3: (2,1), 4: (2,1)},
          "deep": {4: (3,2), 5: (0,1)}}


def reference(cfg):
    raw = (prev.REPORT/f"seed{cfg['seed']}"/"trace.jsonl").read_bytes()
    require(sha256(raw).hexdigest() == ARCHIVES[cfg["seed"]], "Previous trace changed")
    old, *events = [json.loads(line) for line in raw.splitlines()]
    old_cases, _ = prev.reference(old)
    for k in ("projector","anchor","assets","calibration","basis","basis_sha","context",
              "context_sha","head_prompts","reference_sha","threads","shape","vocab","eos",
              "max_seconds","max_ticks","max_tokens","policy"):
        require(cfg[k] == old[k], f"Calibration or protocol changed: {k}")
    require(cfg["params"] == dict(old["params"], drive=.5, degree=4), "Signed protocol changed")
    encoded = json.dumps(cfg["cases"], sort_keys=True, separators=(",", ":")).encode()
    require(sha256(encoded).hexdigest() == PANEL, "Panel changed")
    cases = {c["key"]: c for c in cfg["cases"]}
    require(len(cases) == len({c["prompt"] for c in cases.values()}) == 64, "Panel duplicates")
    groups = defaultdict(dict)
    for key,c in cases.items():
        require(c["split"] == "heldout" and c["repeat"] == (key in old_cases), "Split mismatch")
        if c["repeat"]:
            require(all(c[k] == value for k,value in old_cases[key].items()), "Archive case drift")
        if c["contrast"] == "lexical":
            continue
        x = c["content_ids"]
        require(x[:-1].count(x[-1]) == 1 and x[x.index(x[-1])+1+c["gap"]] == c["target"],
                "Target position")
        groups[c["pair"]][c["assignment"], c["role"]] = c
    require(len(groups) == 15, "Missing role contrast")
    for g in groups.values():
        require(set(g) == {(0,0), (0,1), (1,0), (1,1)}, "Missing permutation")
        for i in range(2):
            left, right = g[i,0], g[i,1]
            require(left["content_ids"][:-1] == right["content_ids"][:-1]
                    and left["content_ids"][-1] != right["content_ids"][-1]
                    and left["target"] != right["target"]
                    and left["target"] == g[1-i,1]["target"], "Unpaired question")
            a,b = g[0,i],g[1,i]
            require(Counter(a["raw_ids"]) == Counter(b["raw_ids"]) and a["gap"] == b["gap"],
                    "Changed inventory or gap")
    baseline = {e["row"]["case_id"]:e["row"] for e in events if e["kind"] == "free"
                and e["stage"] == "B" and e["row"]["case_id"] in cases}
    require(len(baseline) == 32, "Archive coverage")
    return cases, baseline


def check_baseline(t, case):
    # Reconstruct the one-way choice from the reciprocal receipt, then
    # independently check the reverse competition, including all losers.
    rev = t["reverse"]
    forward = dict(t, selected_lag=rev["before"], selection="fallback")
    if any(v["energy"] is not None and v["energy"] >= .25 for v in t["scales"]):
        forward["selection"] = "contrast"
    prev.prior.check_selection(forward, case, "B")
    prev.check_reverse(t, forward, case, "B")
    require("signed" not in t, "Baseline uses signed memory")


def check_read(t, a, case, mode, vec=None, *, frames=FRAMES, negated=NEGATED):
    """Check ownership and sign using independent labels, then the read decision."""
    s = t["signed"]
    rev = t["reverse"]
    require(s["intervention"] == INTERVENTION[mode] and s["before"] == a["selected_lag"]
            and all(a[k] == t[k] for k in ("reverse","scales","rotated","rank","content_count",
                                           "truncated","shift_values")), "Changed upstream signal")
    entries, votes = s["readings"], rev["votes"]
    require(len(entries) == len(votes), "Missing signed occurrence")
    ids = case["content_ids"]
    family = case["family"]
    values = []
    selected = None
    for v,r in zip(votes, entries, strict=True):
        j = rev["addresses"][0]+v["lag"]
        polarity = -1 if j in negated.get(family, set()) else 1
        owner, depth = frames.get(family, {}).get(j, (None,0))
        require((r["lag"],r["polarity"],r["scope"],r["depth"]) ==
                (v["lag"],polarity,owner,depth), "Polarity or scope mismatch")
        affinity = r["affinity"]
        require(abs(affinity) <= 1+1e-8, "Invalid affinity")
        if owner is None or mode == "D":
            require(affinity == v["cycle"], "Unscoped affinity drift")
        elif vec:
            score = max(0., v["alignment"])*float(vec(ids[owner]) @ vec(ids[-1]))
            require(abs(affinity-score) < 1e-8, "Wrong scope affinity")
        else:
            require((affinity >= .8) == (ids[owner] == ids[-1]), "Owner mismatch")
        sign = 1 if mode == "C" else max(0, polarity) if mode == "E" else polarity
        w = affinity*sign if affinity >= .8 else 0.
        require(w == r["weight"] and abs(r["drive"]) <= 1+1e-9, "Signed weight or drive")
        values.append((ids[j], w))
        if selected is None and w > 0 and r["drive"] >= .5:
            selected = v["lag"]
    for (token,_),r in zip(values, entries, strict=True):
        # Scalar replay uses a fourth-power kernel. No operator import.
        if vec:
            terms = [w * float(vec(token) @ vec(tid))**4 for tid,w in values]
            result = math.fsum(terms)/max(1e-12, math.fsum(map(abs, terms)))
            require(abs(result-r["drive"]) < 1e-8, "Kernel replay mismatch")
        else:
            same = [w for tid,w in values if tid == token]
            if any(same):
                # The tested distinct colors have small cross terms. Assets
                # mode above checks the full, continuous result instead.
                require((r["drive"] >= .5) == (sum(same) >= .5*sum(map(abs, same))),
                        "Unexpected sign after cancellation")
    if not votes:
        selected, why = a["selected_lag"], "no_candidates"
    elif selected is None:
        why = "no_support"
    else:
        why = "unchanged" if selected == a["selected_lag"] else "reassigned"
    rule = "signed" if why in ("no_support","reassigned") else a["selection"]
    status = "no_support" if why == "no_support" else a["status"]
    require((t["selected_lag"], s["reason"], t["selection"], t["status"]) ==
            (selected,why,rule,status), "Read decision drift")
    return len(values)


def replay(cfg, cases, records, assets):
    # Each mode shares the exact pre-intervention reverse trace checked above.
    reader, vec = prev.replay(cfg, cases, {k:records[k] for k in "AB"}, assets)
    count = 0
    for mode in INTERVENTION:
        for key,r in records[mode].items():
            require(reader.decode_tokens(r["surface_ids"]).strip() == r["observed_output"],
                    "Surface output drift")
            count += check_read(r["successor_trace"], records["A"][key]["successor_trace"],
                                cases[key], mode, vec)
    print(f"seed {cfg['seed']}: {count} signed occurrence checks")


def metrics(rows, cases):
    groups = defaultdict(list)
    for k,r in rows.items():
        c = cases[k]
        if c["contrast"] == "lexical":
            groups["lexical"].append(r)
            continue
        groups[c["family"]].append(r)
        groups["all_roles"].append(r)
        if c["family"] in {"negative","nested"}:
            groups["old_failures"].append(r)
        if c["family"] in CHALLENGE:
            groups["challenge"].append(r)
        if not c["repeat"]:
            groups["novel"].append(r)
        if c["family"] in CROSS:
            groups["cross"].append(r)
        if c["family"] in ERASE:
            groups["erase_subset"].append(r)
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
    panels = [("negative","Отрицание"), ("nested","Вложенность"),
              ("delayed","Через наречия"), ("trailing","Отрицание в конце"),
              ("cancel","Исключение варианта"), ("child","Два предмета"),
              ("comma","Оборот с which"), ("joint","Вложенность и знак"),
              ("deep","Два уровня"), ("idiom","Оборот anything but"),
              ("gap","Слово clearly"), ("lure","Цвет скамьи"), ("order","Смена порядка"),
              ("palette","Вторая палитра"), ("limit","За окном памяти")]
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="950" height="756" '
             'viewBox="0 0 950 756" font-family="Arial, sans-serif">',
             '<title>Точный цвет и EOS по всем ролевым сериям</title>',
             '<rect width="950" height="756" fill="#f3f6f9" rx="14"/>']

    def label(x,y,value,size=17,fill="#183349"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}">{value}</text>')

    label(26,35,f"Seed {summary['seed']}   /   Правильный цвет и завершение ответа",22)
    label(285,73,"A   Двунаправленная память",18,"#506481")
    label(605,73,"B   Знаковая память",18,"#007764")
    for idx,(key,name) in enumerate(panels):
        top = 94+42*idx
        label(26,top+17,name)
        for stage,x,color in (("A",285,"#506481"), ("B",605,"#007764")):
            m = summary["metrics"][stage][key]
            n, good = m["n"], m["exact_eos"]
            for width,paint in ((196, "#dce4ec"),(196*good/n, color)):
                parts.append(f'<rect x="{x}" y="{top}" width="{width}" height="20" '
                             f'fill="{paint}" rx="3"/>')
            label(x+210,top+17,f"{good}/{n}",17,color)
    label(26,732,"Каждая строка охватывает два вопроса и обе перестановки цветов.",15)
    return "\n".join(parts+["</svg>", ""])


PUBLISHED = {71: "84811d7aabf4e84c63b7320ed12a32880f94a46905505d0ea086a6490fd7b210",
             83: "da74b0e18570d1d6b8c304d7686cc0d6df9108ad159beac4f1dd4b26111707d0"}


def audit(directory, assets=None, *, published=False):
    raw = (directory/"trace.jsonl").read_bytes()
    cfg, *events, end = [json.loads(line) for line in raw.splitlines()]
    require(cfg["kind"] == "config" and cfg["base"] == BASE and cfg["seed"] in ARCHIVES
            and end["kind"] == "end" and end["restored"] == cfg["initial"]
            and end["release_permitted"] is False
            and end["swr_skipped_reason"] == "read_only_free_generation_no_sleep_requested",
            "Wrong identity or incomplete rollback")
    files = {"tools/limited_run.py", "tools/probes/native_full_vocab_retention.py",
             "tools/probes/successor_ab.py", "tools/probes/multiscale_ab.py",
             "tools/probes/reciprocal_ab.py", "tools/probes/signed_ab.py"}
    files.update(p.relative_to(ROOT).as_posix()
                 for p in (ROOT/"ziwago/cognition/language/assets").glob("*.json"))
    require(files == set(cfg["source"]["files"]), "Source inventory")
    for name in files:
        require(sha256((ROOT/name).read_bytes()).hexdigest() == cfg["source"]["files"][name],
                f"Changed source {name}")
    cases, baseline = reference(cfg)
    records, restored, ticks = defaultdict(dict), [], 0
    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(["stage","case","family","prompt","expected","output","decision_ids",
                     "finish","exact_eos","target_lag","reciprocal_lag","selected_lag",
                     "outcome","drive_by_lag","ticks"])
    for ev in events:
        m = ev["stage"]
        require(len(restored) < len(MODES) and m == list(MODES)[len(restored)], "Stage order")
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
            check_baseline(t, c)
            if k in baseline:
                require(r == baseline[k], "Historical answer differs")
        else:
            require(k in records["A"], "Missing reference")
            a = records["A"][k]
            check_read(t, a["successor_trace"], c, m)
            if t["selected_lag"] == a["successor_trace"]["selected_lag"]:
                require(all(r[field] == a[field] for field in
                            ("first_query","decision_ids","observed_receipt_sha256")),
                        "Unchanged read changed decoder")
        ticks += r["physical_ticks"]
        records[m][k] = r
        s = t.get("signed", {})
        drives = " ".join(f"{e['lag']}={e['drive']:.6f}" for e in s.get("readings", []))
        writer.writerow([m,k,c["family"],c["prompt"],c["color"],r["observed_output"],
                         json.dumps(r["decision_ids"]),r["finish_reason"],r["exact_eos"],
                         c["gap"]+1 if c["gap"] is not None else None,
                         s.get("before", t["selected_lag"]),t["selected_lag"],
                         s.get("reason", t["reverse"]["reason"]),drives,r["physical_ticks"]])
    require(restored == list(MODES) and end["ticks"] == ticks <= cfg["max_ticks"]
            and set(records["A"]) == set(records["B"]) == set(cases)
            and set(records["C"]) == set(records["D"]) ==
                {k for k,c in cases.items() if c["family"] in CROSS}
            and set(records["E"]) == {k for k,c in cases.items() if c["family"] in ERASE},
            "Missing comparison or rollback")
    if published:
        # Only for the exact prior artifacts on commit 80892ca. Never accept
        # a new or edited trace in lieu of verifying its live source.
        require(sha256(raw).hexdigest() == PUBLISHED[cfg["seed"]], "Published trace changed")
    else:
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
    parser.add_argument("--assets", type=Path, help="Retokenize, solve forward ridge and verify signed inhibition")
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
