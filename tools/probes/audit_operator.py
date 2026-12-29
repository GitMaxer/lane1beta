"""Independent replay of online updates and native rollouts. Python 3.11+."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.probes import audit_resume as prior
from tools.probes.audit_successor import check_free, digest, framed, require, source_digest, summarize

REPORT = ROOT / "reports/research/operator_memory"
BASE = "f47bdeee9602742266e1a6df082ac8ac292794ed"
PANEL = "d66686d3f367d565911ae30b718111b3fc697a758de2a1ac21b259318d7c1f5d"
STREAMS = {
    "B": "e73bcef272f9bd556d04b47aeea176c92d8c00f2f4fcfdd6aaf7a5a6e2664122",
    "D": "4ba0516706014d63f4499ceff5033aa1ca43e626c125cd97ded2183af520d4ae",
    "E": "3ec47ca6dcfda583e3f2942d14cb7b1889b31fe3d72ee73afc594443f4ef870b",
}
PUBLISHED = {71: "84c967090b8666fc9c953f66806094a22fecd24390e086c44cd6ee970f6d445f",
             83: "b5cdbcb9890d552d382dc981c3a7450185f93de8c3c9dd90ff22c618e5b057fb"}
NEW = {"distance", "nonce", "reverse", "shared", "inner", "unseen"}
CONTROL = {"idiom", "negative", "nonce", "reverse"}
FRAMES = {**prior.RESUMED, "inner": {4:(2,1), 6:(2,1), 7:(0,0), 8:(0,0)}}
# Independent annotations, in content coordinates. Never imported by Flat.
NEGATED = {
    "A": {**prior.NEGATED, "inner": {7}},
    "B": {**prior.NEGATED, "idiom": {2,7}, "distance": {2,7}, "nonce": {1,4},
          "reverse": {2,5}, "shared": {4,9}, "inner": {4,7}},
    "C": {}, "D": {}, "E": {"nonce": {2,5}, "reverse": {1,4}},
}


def fingerprint(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def memory_digest(state):
    """Check the typed handoff hash, independently of Torch."""
    def encode(v):
        if v is None:
            return framed(b"n", b"")
        if type(v) is bool:
            return framed(b"b", b"1" if v else b"0")
        if type(v) is str:
            return framed(b"s", v.encode())
        if type(v) is int:
            return framed(b"i", str(v).encode())
        if type(v) is float:
            return framed(b"f", struct.pack(">d", v))
        count = struct.pack(">Q", len(v))
        if isinstance(v, list):
            return framed(b"l", count) + b"".join(map(encode, v))
        pairs = [(framed(b"s", k.encode()), encode(value)) for k,value in v.items()]
        return framed(b"d", count) + b"".join(
            k+child for k,child in sorted(pairs, key=lambda it: sha256(it[0]).digest()))
    return digest(encode(state))


def reference(cfg, assets):
    directory = prior.REPORT/f"seed{cfg['seed']}"
    for name,value in prior.audit(directory, assets, published=True).items():
        require((directory/name).read_bytes() == value.encode(), "Prior evidence changed")
    old,*events = [json.loads(line) for line in (directory/"trace.jsonl").read_bytes().splitlines()]
    # Warming new token strings changes the BPE cache in initial/fixed digests.
    for k in ("projector","anchor","assets","calibration","basis","basis_sha","context",
              "context_sha","head_prompts","reference_sha","threads","shape","vocab","eos",
              "max_seconds","max_ticks","max_tokens","policy","params"):
        require(cfg[k] == old[k], f"Configuration drift: {k}")
    files = {**old["source"]["files"], "tools/probes/operator_ab.py":
             sha256(Path(__file__).with_name("operator_ab.py").read_bytes()).hexdigest()}
    require(cfg["source"]["files"] == files, "Live source drift")
    require(fingerprint(cfg["cases"]) == PANEL and cfg["cases"][:72] == old["cases"],
            "Panel changed")
    cases = {c["key"]:c for c in cfg["cases"]}
    require(len(cases) == len({c["prompt"] for c in cases.values()}) == 96, "Duplicate stimulus")
    for name in NEW:
        g = {(c["assignment"], c["role"]):c for c in cases.values() if c["family"] == name}
        require(set(g) == {(0,0),(0,1),(1,0),(1,1)}, "Missing permutation")
        for (i,j),c in g.items():
            x = c["content_ids"]
            require(c["split"] == "heldout" and x[:-1].count(x[-1]) == 1
                    and x[x.index(x[-1])+1+c["gap"]] == c["target"]
                    and x[:-1] == g[i,1-j]["content_ids"][:-1] and x[-1] != g[i,1-j]["content_ids"][-1]
                    and c["target"] != g[i,1-j]["target"] and c["target"] == g[1-i,1-j]["target"]
                    and Counter(c["raw_ids"]) == Counter(g[1-i,j]["raw_ids"]), "Broken contrast")
    return cases, {e["row"]["case_id"]:e["row"] for e in events
                   if e["kind"] == "free" and e["stage"] == "F"}


def learning(stage, examples, freeze, cases, sensory=None):
    """Reconstruct evidence from paired observations, never from test answers."""
    memory = freeze["memory"]
    require(memory_digest(memory) == freeze["memory_sha"], "Invalid memory fingerprint")
    if stage not in STREAMS:
        require(not examples and memory is None, "Unexpected training")
        return {}
    return check_pairs(examples, memory, cases, sensory, checksum=STREAMS[stage], count=40)


def check_pairs(examples, memory, cases, sensory, *, checksum, count):
    """Check all credit assignments and the resulting table against a fixed corpus."""
    samples, stats = [], {}
    for i, example in enumerate(examples):
        r = example["receipt"]
        a,b = r["statement_ids"], r["observation_ids"]
        samples.append([example["statement"], example["observation"], a, b])
        require(example["index"] == i and r["status"] == "updated"
                and a[:3] == b[:3] and a[-1] == b[-1] and len(b) == 5,
                "Invalid teaching event")
        # This stream uses two distinct tokens on a single calibrated axis.
        sign = 1 if a[-2] == b[-2] else -1
        require(.9 <= sign*r["agreement"] <= 1+1e-10, "Invalid sensory feedback")
        if sensory:
            reader, vec, axes, context = sensory
            import torch
            for sentence,raw in zip(samples[-1][:2], (a,b), strict=True):
                require(reader.encode_text(sentence) == raw, "Teaching tokens changed")
                pos = [j for j,t in enumerate(raw) if reader.clause_content_ids([t])]
                heads = [j for j in pos[:-1] if float(vec(raw[j+1]) @ context) >= .9]
                attrs = [j for j in pos if float((axes @ vec(raw[j])).norm()) >= .5]
                require(heads == [1] and attrs == [len(raw)-2], "Invalid head or attribute")
            cosine = float(torch.cosine_similarity(axes @ vec(a[-2]), axes @ vec(b[-2]), dim=0))
            require(abs(cosine-r["agreement"]) < 1e-9, "Feedback mismatch")
        span = a[3:-2]
        fragments = {tuple(span[j:k]) for j in range(len(span))
                     for k in range(j+1,min(len(span),j+3)+1)}
        changes = r["changes"]
        require({tuple(c["ids"]) for c in changes} == fragments
                and len(changes) == len(fragments), "Wrong fragment credit")
        for change in changes:
            key = tuple(change["ids"])
            n, w = stats.pop(key, (0, 0.))
            require(change["support"] == n+1 and change["error"] == sign-w
                    and abs(change["weight"] - (w+(sign-w)/min(8,n+1))) < 1e-12,
                    "Prediction error mismatch")
            stats[key] = (n+1, change["weight"])
    require(fingerprint(samples) == checksum and len(examples) == count, "Teaching stream drift")
    train_heads = {a[1] for _,_,a,b in samples}
    colors = {a[-2] for _,_,a,b in samples}
    for c in cases.values():
        if c["contrast"] == "role":
            require(train_heads.isdisjoint(c["raw_ids"]), "Training noun in role test")
        if c["family"] in NEW:
            require(colors.isdisjoint(c["raw_ids"]), "Training color in transfer test")
    require(memory == dict(version=1, rows=[[list(k),n,w] for k,(n,w) in stats.items()]),
            "Frozen memory not explained by updates")
    firm = {k:v for k,v in stats.items() if v[0] >= 3 and abs(v[1]) >= .65}
    return {k:v for k,v in firm.items() if not any(
        len(other) == len(k)+1 and count == v[0] and k in (other[1:],other[:-1])
        for other,(count,_) in firm.items())}


def check_trace(row, c, stage, active, vec=None, *, frames=FRAMES, negated=NEGATED):
    """Match the raw BPE prefix independently, then check every signed vote."""
    t = row["successor_trace"]
    if stage == "A":
        require("operators" not in t, "Treatment in literal baseline")
    else:
        raw = c["raw_ids"]
        positions = [p for p,i in enumerate(raw) if i in c["content_ids"]]
        ids = raw[positions[0]:positions[-1]]
        options = []
        for key,(n,w) in active.items():
            for i in range(len(ids)-len(key)+1):
                if ids[i:i+len(key)] == list(key):
                    options.append((i, -len(key), dict(start=i, ids=list(key), support=n, weight=w)))
        matches, start = [], 0
        for p, negative_size, event in sorted(options):
            if p >= start:
                matches.append(event)
                start = p-negative_size
        require(matches == t["operators"], "Operator match drift")
    require(t["signed"]["resume"] is True, "Missing owner restoration")
    reverse = t["reverse"]
    hit = next((v["lag"] for v in reverse["votes"] if v["cycle"] >= .80), None)
    rule = "reciprocal" if hit else "contrast" if any(
        item["energy"] is not None and item["energy"] >= .25 for item in t["scales"]) else "fallback"
    before = {k:v for k,v in t.items() if k not in ("signed", "operators")}
    lag = hit or reverse["before"]
    before.update(selected_lag=lag, selection=rule,
                  status="recalled" if lag else t["scales"][0]["status"])
    prior.first.check_baseline(before, c)
    return prior.first.check_read(t, before, c, "B", vec, frames=frames, negated=negated[stage])


def metrics(rows, cases, *, new=NEW, control=CONTROL):
    groups = {}
    for family in sorted({r["family"] for r in rows.values() if r["contrast"] == "role"}):
        groups[family] = [r for r in rows.values() if r["family"] == family]
    for key,condition in (
        ("lexical", lambda r: r["contrast"] == "lexical"),
        ("previous", lambda r: r["family"] not in new and r["contrast"] == "role"),
        ("transfer", lambda r: r["family"] in new),
        ("control", lambda r: r["family"] in control),
        ("artificial", lambda r: r["family"] in {"nonce","reverse"}),
        ("all_roles", lambda r: r["contrast"] == "role"),
    ):
        groups[key] = [r for r in rows.values() if condition(r)]
    result = {}
    for key,values in groups.items():
        if values:
            data = result[key] = summarize(values)
            if key != "lexical":
                correct = [r for r in values if
                           r["successor_trace"]["selected_lag"] == cases[r["case_id"]]["gap"]+1]
                data["right_occurrence"] = len(correct)
                data["right_occurrence_exact_eos"] = sum(r["exact_eos"] for r in correct)
    return result


def selected(stage, c):
    if stage == "A":
        return c["contrast"] == "lexical" or c["family"] in NEW | {"negative","idiom","joint"}
    if stage == "B":
        return True
    if stage == "E":
        return c["family"] in {"nonce","reverse"}
    return c["family"] in CONTROL


def chart(summary):
    """Same stimuli in each column. Label every bar with its denominator."""
    groups = summary["metrics"]
    elements = ['<svg xmlns="http://www.w3.org/2000/svg" width="930" height="620" '
                'viewBox="0 0 930 620" font-family="Arial,sans-serif">',
                '<title>Проверка памяти операторов на одних и тех же вопросах</title>',
                '<rect width="930" height="620" fill="#f3f6f9" rx="14"/>']

    def label(x,y,text,size=17,fill="#183349"):
        elements.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}">{text}</text>')

    def bar(x,y,stage,group,color,width):
        data = groups[stage][group]
        n,good = data["n"],data["exact_eos"]
        for w,paint in ((width, "#dae3eb"), (width*good/n, color)):
            elements.append(f'<rect x="{x}" y="{y}" width="{w:g}" height="15" rx="3" '
                            f'fill="{paint}"/>')
        label(x+width+10,y+14,f"{good}/{n}",16)

    label(26,39,f"Память операторов   /   seed {summary['seed']}",24)
    label(26,68,"Точный цвет и EOS в свободном ответе",16,"#456279")
    green, blue = "#007767", "#46688d"
    label(310,101,"A    Встроенные отрицания",17,blue)
    label(610,101,"B    Обученная память",17,green)
    for i,(group,name) in enumerate((
        ("idiom","anything but"), ("distance","far from"), ("inner","Вложенный оборот"),
        ("shared","nothing but и anything but"), ("artificial","Вымышленные слова"),
        ("unseen","Незнакомое by no means"), ("previous","Прежние ролевые вопросы"),
        ("transfer","Новые ролевые вопросы"),
    )):
        y = 120+i*36
        label(26,y+14,name)
        bar(310,y,"paired_A",group,blue,192)
        bar(610,y,"B",group,green,192)
    elements.append('<path d="M26 421H902" stroke="#bcc9d6"/>')
    label(26,456,"Действие обратной связи на 16 контрольных вопросах",20)
    for i,(stage,name,color) in enumerate((
        ("C","C    Пустая память",blue), ("D","D    Перестановка исходов",blue),
        ("B","B    Парные наблюдения",green),
    )):
        x = 26+295*i
        label(x,492,name,16,color)
        bar(x,509,stage,"control",color,182)
    label(26,563,"Одни и те же фразы повторяются на двух seed. Верхние строки входят в итоги своих серий.",15)
    label(26,589,"A включает проверенные прежние ответы. На всех новых вопросах оба режима запущены заново.",15)
    return "\n".join(elements+["</svg>", ""])


def audit(directory, assets=None):
    raw = (directory/"trace.jsonl").read_bytes()
    cfg,*events,end = [json.loads(line) for line in raw.splitlines()]
    require(cfg["kind"] == "config" and cfg["base"] == BASE and cfg["seed"] in prior.PUBLISHED
            and end["kind"] == "end" and end["restored"] == cfg["initial"]
            and end["release_permitted"] is False
            and end["swr_skipped_reason"] == "read_only_free_generation_no_sleep_requested",
            "Wrong identity or incomplete rollback")
    cases, archived = reference(cfg, assets)
    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(["stage","case","family","prompt","original_target","output","decision_ids",
                     "finish","exact_eos","target_lag","selected_lag","reason","operators","ticks"])
    records, learning_logs, active, ticks = {}, {}, {}, 0
    events = iter(events)

    def take(kind, stage):
        event = next(events, None)
        require(event and (event["kind"], event["stage"]) == (kind, stage), "Stage coverage")
        return event

    for stage in "ABCDE":
        training = [take("learn", stage) for _ in range(40)] if stage in STREAMS else []
        freeze = take("freeze", stage)
        learning_logs[stage] = (training, freeze)
        active[stage] = learning(stage, training, freeze, cases)
        require((freeze["state"] != cfg["fixed"]) == bool(training), "Unexplained training state")
        records[stage] = {}
        for k,c in cases.items():
            if not selected(stage, c):
                continue
            r = take("free", stage)["row"]
            require(r["case_id"] == k, "Case order drift")
            check_free(r, c, cfg, "signed_resume" if stage == "A" else "induced", cfg["eos"])
            check_trace(r, c, stage, active[stage])
            if stage == "A" and k in archived:
                require(r == archived[k], "Historical sentinel changed")
            ticks += r["physical_ticks"]
            records[stage][k] = r
            t = r["successor_trace"]
            writer.writerow([stage,k,c["family"],c["prompt"],c["color"],r["observed_output"],
                             json.dumps(r["decision_ids"]), r["finish_reason"],r["exact_eos"],
                             c["gap"]+1 if c["gap"] is not None else None, t["selected_lag"],
                             t["signed"]["reason"], json.dumps(t.get("operators",[])),
                             r["physical_ticks"]])
        after = take("restore", stage)
        require(after["state"] == freeze["state"] and after["cleared"] == cfg["fixed"]
                and after["projector"] == cfg["projector"] and after["ticks"] == ticks,
                "State, projector or tick drift")
    require(next(events, None) is None and ticks == end["ticks"] <= cfg["max_ticks"],
            "Unexpected records or ticks")
    # Historical receipts must match the published bytes. Fresh runs
    # continue to require the exact runtime that is being audited.
    require(sha256(raw).hexdigest() == PUBLISHED[cfg["seed"]]
            or cfg["source"]["runtime_source_sha256"] == source_digest(), "Live source drift")
    paired = {**archived, **records["A"]}
    for rows in (paired, records["C"], records["D"], records["E"]):
        for k,r in rows.items():
            prior.compare(r, records["B"][k])
    require(records["C"] == records["D"], "Cold/shuffled controls diverged")
    if assets:
        import torch
        reader, vec = prior.first.prev.replay(
            cfg, cases, {"A":records["B"], "B":records["B"]}, assets)
        sensory = (reader, vec, torch.tensor(cfg["basis"], dtype=torch.float64),
                   torch.tensor(cfg["context"], dtype=torch.float64))
        count = 0
        for stage,rows in records.items():
            learning(stage, *learning_logs[stage], cases, sensory)
            for k,r in rows.items():
                require(reader.decode_tokens(r["surface_ids"]).strip() == r["observed_output"],
                        "Surface drift")
                count += check_trace(r, cases[k], stage, active[stage], vec)
        print(f"seed {cfg['seed']}: 120 teaching pairs, {count} signed occurrence checks")

    changes = {k: ("gained" if records["B"][k]["exact_eos"] else "lost") for k in cases
               if paired[k]["exact_eos"] != records["B"][k]["exact_eos"]}
    flips = sum(r["decision_ids"] == [cases[k[:-1]+str(1-r["role"])]["target"], cfg["eos"]]
                and records["B"][k]["exact_eos"] for k,r in records["E"].items())
    summary = dict(seed=cfg["seed"], trace_sha256=sha256(raw).hexdigest(),
                   resume_archive=prior.PUBLISHED[cfg["seed"]], changes=changes,
                   metrics={stage:metrics(rows, cases) for stage,rows in dict(records, paired_A=paired).items()},
                   active_spans={k:len(v) for k,v in active.items()}, flipped_exact_eos=flips,
                   free_answers=sum(map(len,records.values())), ticks=ticks,
                   projector_sha=cfg["projector"], restored=end["restored"])
    return {"summary.json": json.dumps(summary, indent=2, allow_nan=False, sort_keys=True)+"\n",
            "answers.csv": table.getvalue(), "compare.svg": chart(summary)}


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
        print("Correct flips against original targets", data["flipped_exact_eos"])


if __name__ == "__main__":
    main()
