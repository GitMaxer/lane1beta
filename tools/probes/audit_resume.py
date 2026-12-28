"""Combined verifier for the published signed experiment and its follow-up."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.probes import audit_signed as first
from tools.probes.audit_successor import check_free, require, source_digest, summarize

REPORT = first.REPORT/"resume"
BASE = "80892ca19da6b47e1a7391e432698af93734ab3c"
PANEL = "78550ad2a8d41962c3883b22dec77e604ae047117c0e2b837fa2fa5bba44bd6e"
PUBLISHED = {71: "7587f48c646c4870c341c32b87539a80cfbb6d406609cd9a36aa99b7e283036b",
             83: "f7f20e3ecb4945863b9bf9aa33c790d2950b635c6b2ca87db2d916af1dad99b4"}
EXTRA = {"transfer-0", "transfer-1"}
FRAMES = {**first.FRAMES, "transfer-0": {4: (2,1)}, "transfer-1": {4:(2,1), 5:(2,1)}}
NEGATED = {**first.NEGATED, "transfer-1": {4,6}}
# The annotated resumed head has content index 0, or 6 for the second
# outer object in the original nested pair. No runtime grammar is called.
RETURN = {"nested": {5:(0,0), 11:(6,0)}, "child": {5:(0,0)}, "comma": {6:(0,0)},
          "joint": {5:(0,0), 6:(0,0)}, "transfer-0": {6:(0,0)},
          "transfer-1": {6:(0,0), 7:(0,0)}}
RESUMED = {f:{**values, **RETURN.get(f,{})} for f,values in FRAMES.items()}


def original(seed, assets):
    directory = first.REPORT/f"seed{seed}"
    files = first.audit(directory, assets, published=True)
    for name,value in files.items():
        require((directory/name).read_bytes() == value.encode(), f"Prior evidence changed: {name}")
    cfg,*events = [json.loads(line) for line in (directory/"trace.jsonl").read_bytes().splitlines()]
    return cfg, {e["row"]["case_id"]:e["row"] for e in events
                 if e["kind"] == "free" and e["stage"] == "B"}


def reference(cfg, old):
    for k in ("projector","anchor","assets","calibration","basis","basis_sha","context",
              "context_sha","head_prompts","reference_sha","threads","shape","vocab","eos",
              "max_seconds","max_ticks","max_tokens","policy","params","initial","fixed"):
        require(cfg[k] == old[k], f"Different start or configuration: {k}")
    files = {**old["source"]["files"], "tools/probes/resume_ab.py":sha256(Path(__file__)
             .with_name("resume_ab.py").read_bytes()).hexdigest()}
    require(cfg["source"]["files"] == files, "Live source drift")
    encoded = json.dumps(cfg["cases"], sort_keys=True, separators=(",", ":")).encode()
    require(sha256(encoded).hexdigest() == PANEL and cfg["cases"][:64] == old["cases"],
            "Panel changed")
    cases = {c["key"]:c for c in cfg["cases"]}
    require(len(cases) == len({c["prompt"] for c in cases.values()}) == 72, "Duplicate stimulus")
    for group in EXTRA:
        g = {(c["assignment"], c["role"]):c for c in cases.values() if c["family"] == group}
        require(set(g) == {(0,0),(0,1),(1,0),(1,1)}, "Incomplete transfer")
        for (i,j),c in g.items():
            x = c["content_ids"]
            require(c["split"] == "heldout" and x[:-1].count(x[-1]) == 1
                    and x[x.index(x[-1])+1+c["gap"]] == c["target"]
                    and x[:-1] == g[i,1-j]["content_ids"][:-1] and x[-1] != g[i,1-j]["content_ids"][-1]
                    and c["target"] != g[i,1-j]["target"] and c["target"] == g[1-i,1-j]["target"]
                    and Counter(c["raw_ids"]) == Counter(g[1-i,j]["raw_ids"]), "Bad transfer contrast")
    return cases


def check_trace(t, case, stage, vec=None):
    """Recover the pre-sign selection from the unchanged reverse votes."""
    rev = t["reverse"]
    hit = next((v["lag"] for v in rev["votes"] if v["cycle"] >= .80), None)
    rule = "reciprocal" if hit else "contrast" if any(
        item["energy"] is not None and item["energy"] >= .25 for item in t["scales"]) else "fallback"
    earlier = {k:v for k,v in t.items() if k != "signed"}
    lag = hit or rev["before"]
    earlier.update(selected_lag=lag, selection=rule,
                   status="recalled" if lag else t["scales"][0]["status"])
    first.check_baseline(earlier, case)
    require(t["signed"].get("resume", False) is (stage == "F"), "Resume intervention changed")
    return first.check_read(t, earlier, case, "B", vec,
                            frames=RESUMED if stage == "F" else FRAMES, negated=NEGATED)


def compare(b, f):
    """Same case, same forward and reverse signals, same output if lag agrees."""
    before, after = b["successor_trace"], f["successor_trace"]
    require(all(before[k] == after[k] for k in ("reverse","scales")), "Changed upstream signal")
    if before["selected_lag"] == after["selected_lag"]:
        require(all(b[k] == f[k] for k in ("decision_ids","observed_receipt_sha256","first_query")),
                "Different decoder response to unchanged read")


def summarize_panel(rows, cases):
    result = summarize(rows)
    result["right_occurrence"] = sum(
        r["successor_trace"]["selected_lag"] == cases[r["case_id"]]["gap"]+1 for r in rows)
    return result


def chart(summary, primary):
    """Show separate denominators for the old panel and transfer attempts."""
    rows = (("negative","Отрицание"), ("nested","Вложенность"),
            ("cancel","Исключение варианта"), ("comma","Оборот с which"),
            ("joint","Вложенность и знак"), ("deep","Два уровня"),
            ("idiom","Оборот anything but"), ("all_roles","Вся ролевая панель"),
            ("transfer","Новые вопросы с which"))
    stages = {"A": primary["metrics"]["A"], **summary["metrics"]}
    elements = ['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="538" '
                'viewBox="0 0 980 538" font-family="Arial,sans-serif">',
                '<title>Точный ответ и EOS на фиксированных весах</title>',
                '<rect width="980" height="538" rx="14" fill="#f3f6f9"/>']

    def label(x,y,t,size=17,fill="#183349"):
        elements.append(f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}">{t}</text>')

    label(25,36,f"Seed {summary['seed']}   /   Правильный цвет и завершение ответа",22)
    for i,(name,tag,color) in enumerate((("A","Базовый","#566986"),
                                          ("B","Знак","#4463b2"),
                                          ("F","Возврат к предмету","#007764"))):
        x = 290 + i*222
        label(x,79,f"{name}   {tag}",17,color)
        for k,(key,title) in enumerate(rows):
            top = 103+k*44
            if i == 0:
                label(25,top+16,title)
            if key not in stages[name]:
                label(x,top+16,"нет замера",15,"#64768b")
                continue
            r = stages[name][key]
            good,n = r["exact_eos"], r["n"]
            for width,paint in ((134, "#dce4ec"),(134*good/n, color)):
                elements.append(f'<rect x="{x}" y="{top}" width="{width}" height="20" '
                                f'fill="{paint}" rx="3"/>')
            label(x+143,top+16,f"{good}/{n}",16,color)
    elements.append('<path d="M25 442H945" stroke="#bcc9d6"/>')
    label(25,510,"Последние 8 вопросов не входят в основную панель. Для каждого режима указан свой знаменатель.",15)
    return "\n".join(elements+["</svg>", ""])


def audit(directory, assets=None, *, published=False):
    raw = (directory/"trace.jsonl").read_bytes()
    cfg,*events,end = [json.loads(line) for line in raw.splitlines()]
    require(cfg["kind"] == "config" and cfg["base"] == BASE and cfg["seed"] in first.PUBLISHED
            and end["kind"] == "end" and end["restored"] == cfg["initial"]
            and end["release_permitted"] is False
            and end["swr_skipped_reason"] == "read_only_free_generation_no_sleep_requested",
            "Wrong identity or incomplete rollback")
    old, baseline = original(cfg["seed"], assets)
    cases = reference(cfg, old)
    records, restored, ticks = {"B":{}, "F":{}}, [], 0
    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(["stage","case","family","prompt","expected","output","decision_ids",
                     "finish","exact_eos","target_lag","selected_lag","reason","ticks"])
    for ev in events:
        m = ev["stage"]
        require(len(restored) < 2 and m == "BF"[len(restored)], "Stage order")
        if ev["kind"] == "restore":
            require(ev["state"] == cfg["fixed"] and ev["projector"] == cfg["projector"]
                    and ev["ticks"] == ticks, "State or tick drift")
            restored.append(m)
            continue
        require(ev["kind"] == "free", "Unexpected record")
        r = ev["row"]
        k = r["case_id"]
        require(k in cases and k not in records[m], "Unknown or repeated question")
        c = cases[k]
        check_free(r, c, cfg, "signed" if m == "B" else "signed_resume", cfg["eos"])
        t = r["successor_trace"]
        check_trace(t,c,m)
        if m == "B" and k in baseline:
            require(r == baseline[k], "Original relative sample changed")
        ticks += r["physical_ticks"]
        records[m][k] = r
        writer.writerow([m,k,c["family"],c["prompt"],c["color"],r["observed_output"],
                         json.dumps(r["decision_ids"]),r["finish_reason"],r["exact_eos"],
                         c["gap"]+1 if c["gap"] is not None else None,
                         t["selected_lag"],t["signed"]["reason"],r["physical_ticks"]])
    require(restored == ["B","F"] and ticks == end["ticks"] <= cfg["max_ticks"]
            and set(records["F"]) == set(cases)
            and set(records["B"]) == {k for k,c in cases.items() if c["family"] in EXTRA|{"comma"}},
            "Missing follow-up records")
    if published:
        require(sha256(raw).hexdigest() == PUBLISHED[cfg["seed"]], "Published trace drift")
    else:
        require(cfg["source"]["runtime_source_sha256"] == source_digest(), "Live source drift")
    # The four repeated B rows have already been checked byte-for-byte.
    paired = {"B":{**baseline, **records["B"]}, "F":records["F"]}
    for k in cases:
        compare(paired["B"][k], paired["F"][k])
    if assets:
        # All 72 questions have a fresh F receipt. Upstream signals coincide
        # across arms, so each unique forward/return pair is solved once.
        reader, vec = first.prev.replay(cfg,cases,{"A":records["F"], "B":records["F"]},assets)
        count = 0
        for stage,rows in records.items():
            for k,r in rows.items():
                require(reader.decode_tokens(r["surface_ids"]).strip() == r["observed_output"],
                        "Surface drift")
                count += check_trace(r["successor_trace"], cases[k], stage, vec)
        print(f"seed {cfg['seed']}: {count} signed occurrence checks in follow-up")
    groups = {}
    for stage,rows in paired.items():
        main = {k:r for k,r in rows.items() if k in baseline}
        groups[stage] = first.metrics(main, cases)
        for key,labels in (("transfer",EXTRA), ("transfer-0",{"transfer-0"}),
                           ("transfer-1",{"transfer-1"})):
            groups[stage][key] = summarize_panel(
                [r for k,r in rows.items() if cases[k]["family"] in labels], cases)
    changes = {k: ("gained" if paired["F"][k]["exact_eos"] else "lost") for k in cases
               if paired["F"][k]["exact_eos"] != paired["B"][k]["exact_eos"]}
    summary = dict(seed=cfg["seed"], trace_sha256=sha256(raw).hexdigest(),
                   signed_archive=first.PUBLISHED[cfg["seed"]], changes=changes, metrics=groups,
                   free_answers=sum(map(len,records.values())), ticks=ticks,
                   projector_sha=cfg["projector"], restored=end["restored"])
    return {"summary.json": json.dumps(summary, indent=2, allow_nan=False, sort_keys=True)+"\n",
            "answers.csv": table.getvalue(),
            "compare.svg": chart(summary, json.loads((first.REPORT/f"seed{cfg['seed']}"/
                                                      "summary.json").read_bytes()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="*")
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--write", action="store_true", help="Derive files in a fresh follow-up run")
    args = parser.parse_args()
    for directory in args.directories or [REPORT/f"seed{s}" for s in first.PUBLISHED]:
        files = audit(directory, args.assets)
        data = json.loads(files["summary.json"])
        if not args.directories:
            require(directory.name == f"seed{data['seed']}", "Seed directory mismatch")
        for name,value in files.items():
            path = directory/name
            if args.write:
                with path.open("x", encoding="utf-8", newline="") as out:
                    out.write(value)
            else:
                require(path.read_bytes() == value.encode(), f"Derived evidence drift {path}")
        print(f"seed {data['seed']}: verified published primary + {data['free_answers']} follow-up answers")
        for stage,groups in data["metrics"].items():
            print(stage, " ".join(f"{k}={groups[k]['exact_eos']}/{groups[k]['n']}"
                                 for k in ("all_roles","comma","transfer")))
        print("Changes", data["changes"])


if __name__ == "__main__":
    main()
