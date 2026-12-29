"""Audit chunk boundaries, delayed credit assignment and unforced Flat decisions."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.probes import audit_operator as prior
from tools.probes.audit_reciprocal import replay
from tools.probes.audit_resume import compare
from tools.probes.audit_successor import check_free, require, source_digest

REPORT = ROOT / "reports/research/operator_stream"
BASE = "aa8667b6c01db7b0f6882fbe0485e7611fdf6e4a"
PANEL = "c408c760965a0ec1048ef83984813ae3b25b69fd03af149c2611fdde60d05ee0"
# Fixed chunks and independently aligned claim/fact corpus in completion order.
CHUNKS = {
    (71,"B"): "bd7252f3cb2072abbf30871ce77f9d0f4d17f3ccb5cbf8905ee6015256a2013f",
    (71,"D"): "461dc2925c54a3fa65974b6637515f6527a34eff94754f6c007d791c826a44a2",
    (83,"B"): "44f6e5c16fa1bd0ff7819cda8e2989b5dc4ccc4c64adb0d1aede76328c942e28",
    (83,"D"): "a41e9dc950de4bcb43bf1dcf02259952aeea80ca058bf5d57a90d68b341489c7",
}
PAIRS = {
    (71,"B"): "a86ff8397b2cf195315a2d2ededea2e5f580818d39a9e3f8a5ab1a2d3b079ce6",
    (71,"D"): "c76c8f7f809250ce6718bf469dc1aae5e1f0807acae1e3e32b2421103b28639c",
    (83,"B"): "f9a340e5b96a597bb6641a8dd8079603e196496512d6dd606df95227ec1e4570",
    (83,"D"): "91806b6e8062325c36ce0a001e4a3a2ee4c0c2a180e0894f060d16780828ca58",
}
PUBLISHED = {71: "af1dc97d1cffc3f656e9a70aa530ca3be8aa1647a600529b78d1a1cb64d95600",
             83: "f2534a90970e9715d58a47d9a6d8d2fd170e4be3fe4c0c7e2e02f9609b8b1c7a"}
NEW = {"insert", "late", "foil", "embedded", "novel"}
CONTROL = {"unseen","idiom","foil"}
FRAMES = {**prior.FRAMES, "embedded":prior.FRAMES["inner"]}
OLD = {**prior.NEGATED["B"], "embedded":{7}}
LEARNED = {**OLD, "unseen":{2,7}, "insert":{4,11}, "late":{4,9},
           "foil":{5,11}, "embedded":{4,7}}
SIGNS = {"A":OLD, "B":LEARNED, "C":{}, "D":{}, "E":LEARNED}


def reference(cfg, assets):
    directory = prior.REPORT/f"seed{cfg['seed']}"
    trace = (directory/"trace.jsonl").read_bytes()
    require(sha256(trace).hexdigest() == prior.PUBLISHED[cfg["seed"]], "Prior trace changed")
    for name,value in prior.audit(directory, assets).items():
        require((directory/name).read_bytes() == value.encode(), "Prior evidence changed")
    old,*events = [json.loads(line) for line in trace.splitlines()]
    for k in ("projector","anchor","assets","calibration","basis","basis_sha","context",
              "context_sha","head_prompts","reference_sha","threads","shape","vocab","eos",
              "max_seconds","max_ticks","max_tokens","policy","params"):
        require(cfg[k] == old[k], f"Configuration drift: {k}")
    files = {**old["source"]["files"], "tools/probes/stream_ab.py":
             sha256(Path(__file__).with_name("stream_ab.py").read_bytes()).hexdigest()}
    require(cfg["source"]["files"] == files, "Live source drift")
    require(prior.fingerprint(cfg["cases"]) == PANEL and cfg["cases"][:96] == old["cases"],
            "Panel changed")
    cases = {c["key"]:c for c in cfg["cases"]}
    require(len(cases) == len({c["prompt"] for c in cases.values()}) == 116, "Duplicate stimulus")
    for family in NEW:
        g = {(c["assignment"],c["role"]):c for c in cases.values() if c["family"] == family}
        require(set(g) == {(0,0),(0,1),(1,0),(1,1)}, "Missing permutation")
        for (i,j),c in g.items():
            x = c["content_ids"]
            require(x[:-1].count(x[-1]) == 1 and x[x.index(x[-1])+1+c["gap"]] == c["target"]
                    and x[:-1] == g[i,1-j]["content_ids"][:-1] and x[-1] != g[i,1-j]["content_ids"][-1]
                    and c["target"] != g[i,1-j]["target"] and c["target"] == g[1-i,1-j]["target"]
                    and Counter(c["raw_ids"]) == Counter(g[1-i,j]["raw_ids"]), "Broken contrast")
    return cases, {e["row"]["case_id"]:e["row"] for e in events
                   if e["kind"] == "free" and e["stage"] == "B"}


def segment(chunks, seed, stage):
    text = [c["text"] for c in chunks]
    key = seed, "D" if stage == "D" else "B"
    require(prior.fingerprint(text) == CHUNKS[key], "Chunk inventory changed")
    # Recover absolute sentence ends without calling the streaming parser.
    matches = list(re.finditer(r"[^.?]+[.?]", "".join(text)))
    units = [m.group().strip() for m in matches]
    require(len(units) == 114 and not any(set(s.split()) & {"green","yellow"}
            for s in (t[:-1] for t in units)), "Unexpected input corpus")
    end, events = 0, []
    for i,c in enumerate(chunks):
        end += len(c["text"])
        r = c["receipt"]
        events.extend(r["events"])
        final = i == len(chunks)-1
        require(r["final"] is final and len(events) == r["clock"] ==
                sum(m.end() <= end for m in matches)
                and (final or not r["unmatched"]), "Premature or delayed processing")
    return units, events, chunks[-1]["receipt"]["unmatched"]


def align(chunks, seed, stage, sensory=None):
    """Recover subject links from words. No supplied head or owner labels."""
    units, events, unmatched = segment(chunks,seed,stage)
    delay = 1 if stage == "C" else 8
    waiting, conflict, pairs, links = {}, set(), [], []
    for i,(text,r) in enumerate(zip(units,events,strict=True), 1):
        expired = [n for n in waiting.values() if n+delay < i]
        require(r["at"] == i and sorted(expired) == sorted(r["expired"]), "Clock or expiry mismatch")
        waiting = {k:n for k,n in waiting.items() if n not in expired}
        if text.endswith("?"):
            require(r["status"] == "question" and "ids" not in r, "Question learned")
            continue
        if sensory:
            reader, vec, axes, context = sensory
            require(reader.encode_text(text[:-1]) == r["ids"], "Stream BPE drift")
        words = text[:-1].split()
        if words[0] != "The" or "and" in words:
            require(r["status"] == "ignored", "Distractor learned")
            continue
        noun, modified = words[1], len(words) > 4
        require(r["head"] == r["ids"][1] and r["span"] == r["ids"][3:-1]
                and bool(r["span"]) == modified, "Incorrect subject or modifier")
        previous = waiting.pop(noun,None)
        if previous is None:
            require(r["status"] == "pending" and "previous" not in r, "Invalid pending trace")
            waiting[noun] = i
            continue
        first = units[previous-1]
        require(r["previous"] == previous and r["delay"] == i-previous, "Wrong predecessor")
        if (len(first.split()) > 4) == modified:
            require(r["status"] == "conflict", "Conflicting evidence used")
            waiting[noun] = previous
            conflict.add(previous)
        elif previous in conflict:
            require(r["status"] == "discarded", "Blocked update")
        else:
            require(r["status"] == "updated" and r["fact_first"] is modified,
                    "Unexpected direction or update")
            a,b = (i,previous) if modified else (previous,i)
            ra,rb = events[a-1],events[b-1]
            # Reinsert each original period for the paired auditor's BPE view.
            payload = dict(status="updated", agreement=r["agreement"], changes=r["changes"],
                           statement_ids=ra["ids"]+[13], observation_ids=rb["ids"]+[13])
            pairs.append(dict(index=len(pairs), statement=units[a-1], observation=units[b-1],
                              receipt=payload))
            links.append((stage,a,b,noun,i-previous,modified,units[a-1],units[b-1],r["agreement"]))
    require(unmatched == list(waiting.values()), "Unmatched observations lost")
    require(all(("changes" in r) == (r["status"] == "updated") for r in events), "Hidden credit")
    for _,a,b,*_ in links:
        # The known experimental blocks are only available here. Do not
        # accept an incidental match across two visits to the same noun.
        base = 2 if min(a,b) < 11 else 12
        require(2 <= abs(a-b) <= 8 and (a-base)//9 == (b-base)//9, "Cross-scene credit")
    require(len(pairs) == (0 if stage == "C" else 48), "Missing delayed assignments")
    metrics = dict(chunks=len(chunks), units=len(events), counts=dict(Counter(r["status"] for r in events)),
                   expired=sum(len(r["expired"]) for r in events), unmatched=unmatched,
                   first_fact=sum(int(row[5]) for row in links), delays=dict(Counter(row[4] for row in links)),
                   updates=sum(len(p["receipt"]["changes"]) for p in pairs))
    return units, pairs, links, metrics


def chart(summary):
    data = summary["metrics"]
    counts = summary["streams"]["B"]["delays"]
    shapes = ['<svg xmlns="http://www.w3.org/2000/svg" width="930" height="606" '
              'viewBox="0 0 930 606" font-family="Arial,sans-serif">',
              '<title>Поток транскрипта и точность ответов Flat</title>',
              '<rect width="930" height="606" rx="14" fill="#f3f6f9"/>']

    def label(x,y,text,size=17,fill="#183349"):
        shapes.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}">{text}</text>')

    def bar(x,y,w,h,paint):
        shapes.append(f'<rect x="{x}" y="{y}" width="{w:g}" height="{h}" rx="3" fill="{paint}"/>')

    green, blue = "#007767", "#46688d"
    label(26,38,f"Обучение на потоке   /   seed {summary['seed']}",24)
    label(26,72,"Точный цвет и EOS",17)
    label(326,72,"A    Прежние пары",17,blue)
    label(620,72,"B    Поток",17,green)
    for i,(group,name) in enumerate((
        ("unseen","Исходный by no means"), ("insert","Вставка перед цветом"),
        ("late","Позднее отрицание"), ("embedded","Вложенный предмет"),
        ("foil","Сравнение с by all means"), ("novel","Незнакомое in no way"),
        ("transfer","Все новые вопросы"),
    )):
        y = 93+i*35
        label(26,y+14,name)
        for x,stage,color in ((326,"A",blue),(620,"B",green)):
            sample = data[stage][group]
            n,good = sample["n"],sample["exact_eos"]
            bar(x,y,192,15,"#dae3eb")
            bar(x,y,192*good/n,15,color)
            label(x+204,y+14,f"{good}/{n}",16)
    shapes.append('<path d="M26 351H902" stroke="#bcc9d6"/>')
    label(26,386,"Сколько связей восстановлено при каждой задержке",20)
    for d in range(1,9):
        x = 56+(d-1)*106
        n = counts.get(d,0)
        bar(x,523-6*n,62,6*n,green)
        label(x+22,513-6*n,n,16,green)
        label(x+25,546,d,16,blue)
    shapes.append('<path d="M26 524H902" stroke="#bcc9d6"/>')
    label(26,580,"Задержка измерена в высказываниях. Значение 1 соответствует соседним репликам.",16)
    return "\n".join(shapes+["</svg>", ""])


def selected(stage, case):
    if stage == "A":
        return case["family"] in NEW | {"unseen","idiom"}
    return stage == "B" or case["family"] in CONTROL


def check_trace(row, c, stage, active, vec=None):
    return prior.check_trace(row, c, "B", active, vec, frames=FRAMES,
                             negated={"B":SIGNS[stage]})


def check_training(training, freeze, seed, cases, sensory=None):
    active, results, texts, aligned, table = {}, {}, {}, {}, io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(["stage","claim_index","fact_index","noun","delay","fact_first",
                     "claim","fact","agreement"])
    for stage,examples in training.items():
        state = freeze[stage]
        memory = state["memory"]
        require(prior.memory_digest(memory) == state["memory_sha"], "Invalid memory fingerprint")
        if stage == "A":
            active[stage] = prior.learning("B", examples, state, cases, sensory)
            continue
        if stage == "E":
            pairs = examples
        else:
            texts[stage],pairs,links,results[stage] = align(examples, seed, stage, sensory)
            writer.writerows(links)
        if stage == "C":
            require(memory is None, "Adjacent memory drift")
            active[stage] = {}
            continue
        aligned[stage] = pairs
        checksum = PAIRS[seed, "D" if stage == "D" else "B"]
        active[stage] = prior.check_pairs(pairs, memory, cases, sensory, checksum=checksum, count=48)
        for c in cases.values():
            if c["family"] in NEW:
                require(all(p["receipt"]["statement_ids"][-2] not in c["raw_ids"]
                            for p in pairs), "Training color in new question")
    require(texts["B"] == texts["C"] and Counter(texts["B"]) == Counter(texts["D"]),
            "Different stream inventory")
    require(freeze["B"]["state"] == freeze["E"]["state"]
            and freeze["B"]["memory"] == freeze["E"]["memory"], "Paired memory mismatch")
    for p,q in zip(aligned["B"],aligned["E"],strict=True):
        require(p["statement"] == q["statement"] and p["observation"] == q["observation"]
                and p["receipt"] == q["receipt"], "Different credit from marked pair")
    return active, results, table.getvalue()


def audit(directory, assets=None):
    raw = (directory/"trace.jsonl").read_bytes()
    cfg,*events,end = [json.loads(line) for line in raw.splitlines()]
    require(cfg["kind"] == "config" and cfg["base"] == BASE and cfg["seed"] in prior.PUBLISHED
            and end["kind"] == "end" and end["restored"] == cfg["initial"]
            and end["release_permitted"] is False
            and end["swr_skipped_reason"] == "read_only_free_generation_no_sleep_requested",
            "Wrong identity or incomplete rollback")
    cases, archived = reference(cfg, assets)
    records, training, frozen = {}, {}, {}
    ticks, cursor = 0, 0

    def take(kind, stage):
        nonlocal cursor
        require(cursor < len(events), "Missing record")
        event = events[cursor]
        require((event["kind"],event["stage"]) == (kind,stage), "Stage coverage")
        cursor += 1
        return event

    for stage in "ABCDE":
        if stage in ("A","E"):
            training[stage] = [take("learn",stage) for _ in range(40 if stage=="A" else 48)]
        else:
            training[stage] = []
            while cursor < len(events) and events[cursor]["kind"] == "chunk":
                training[stage].append(take("chunk",stage))
        frozen[stage] = take("freeze",stage)
        require((frozen[stage]["state"] == cfg["fixed"]) == (stage == "C"), "State drift")
        records[stage] = {}
        for k,c in cases.items():
            if not selected(stage,c):
                continue
            r = take("free", stage)["row"]
            require(r["case_id"] == k, "Case order drift")
            check_free(r,c,cfg,"induced",cfg["eos"])
            if stage == "A" and k in archived:
                require(r == archived[k], "Historical sentinel changed")
            ticks += r["physical_ticks"]
            records[stage][k] = r
        after = take("restore", stage)
        require(after["state"] == frozen[stage]["state"] and after["cleared"] == cfg["fixed"]
                and after["projector"] == cfg["projector"] and after["ticks"] == ticks,
                "State, projector or tick drift")
    require(cursor == len(events) and ticks == end["ticks"] <= cfg["max_ticks"],
            "Unexpected records or ticks")
    paired = {**archived, **records["A"]}
    for rows in (paired, records["C"], records["D"], records["E"]):
        for k,r in rows.items():
            compare(r, records["B"][k])
    require(records["C"] == records["D"], "Incorrect temporal or feedback control")
    require(all(records["B"][k] == r for k,r in records["E"].items()), "Paired response drift")
    sensory = vec = None
    if assets:
        import torch
        reader, vec = replay(
            cfg, cases, {"A":records["B"], "B":records["B"]}, assets)
        sensory = (reader, vec, torch.tensor(cfg["basis"], dtype=torch.float64),
                   torch.tensor(cfg["context"], dtype=torch.float64))
    active, streams, links = check_training(training, frozen, cfg["seed"], cases, sensory)
    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(["stage","case","family","prompt","expected","output","decision_ids",
                     "finish","exact_eos","target_lag","selected_lag","reason","operators","ticks"])
    count = 0
    for stage,rows in records.items():
        for k,r in rows.items():
            c = cases[k]
            if assets:
                require(reader.decode_tokens(r["surface_ids"]).strip() == r["observed_output"],
                        "Surface drift")
            count += check_trace(r,c,stage,active[stage],vec)
            t = r["successor_trace"]
            writer.writerow([stage,k,c["family"],c["prompt"],c["color"],r["observed_output"],
                             json.dumps(r["decision_ids"]), r["finish_reason"],r["exact_eos"],
                             c["gap"]+1 if c["gap"] is not None else None, t["selected_lag"],
                             t["signed"]["reason"], json.dumps(t["operators"]),r["physical_ticks"]])
    # Older snapshots are accepted only byte-for-byte, as in audit_operator.
    require(sha256(raw).hexdigest() == PUBLISHED[cfg["seed"]]
            or cfg["source"]["runtime_source_sha256"] == source_digest(), "Live source drift")
    changes = {k: ("gained" if records["B"][k]["exact_eos"] else "lost") for k in cases
               if paired[k]["exact_eos"] != records["B"][k]["exact_eos"]}
    metrics = {stage:prior.metrics(rows,cases,new=NEW,control=CONTROL)
               for stage,rows in dict(records,paired_A=paired).items()}
    summary = dict(seed=cfg["seed"], trace_sha256=sha256(raw).hexdigest(),
                   operator_archive=prior.PUBLISHED[cfg["seed"]], changes=changes,
                   metrics=metrics, streams=streams, signed_checks=count,
                   active_spans={k:len(v) for k,v in active.items()},
                   free_answers=sum(map(len,records.values())), ticks=ticks,
                   projector_sha=cfg["projector"], restored=end["restored"])
    return {"summary.json": json.dumps(summary, indent=2, allow_nan=False, sort_keys=True)+"\n",
            "answers.csv": table.getvalue(), "links.csv": links, "compare.svg": chart(summary)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="*")
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--write", action="store_true", help="Derive files in a fresh run")
    args = parser.parse_args()
    for directory in args.directories or [REPORT/f"seed{s}" for s in prior.PUBLISHED]:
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
        print(f"seed {data['seed']}: {data['free_answers']} answers, {data['ticks']} ticks")
        for stage,groups in data["metrics"].items():
            print(stage, " ".join(f"{k}={v['exact_eos']}/{v['n']}" for k,v in groups.items()))
        print("B", data["streams"]["B"], "signed checks", data["signed_checks"])


if __name__ == "__main__":
    main()
