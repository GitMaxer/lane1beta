"""Reconstruct the archived stream, episode decisions, credit and native answers."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
from itertools import combinations
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.probes import audit_stream as old, audit_operator as operators
from tools.probes.audit_reciprocal import replay
from tools.probes.audit_resume import compare
from tools.probes.audit_successor import check_free, require, source_digest, summarize

REPORT = ROOT / "reports/research/episodic_memory"
BASE = "2b3864f6c5345a30f0cfc9c314da5e4a847b67d9"
PUBLISHED = {
    71: "639f4b8711d5a840c6e925055223e463416845b4de872495cdda0116f24d4092",
    83: "e2e94df1235f4a23f8040e30768edaab92823d752f3df77d75337e448213387d",
}
ORIGINAL_DRIVER = "7418767c508ecdbcde0528f16cf859b0e951da9cea3fcd7fb47da4a0a02bb14a"
ORDERS = {71:"efc3cf7c6efaf7da1719825ee2ba09a242e4c48564faf9308565580d4599e06d",
          83:"b267c0c78073ef6248eb2af3c874084e878a2917152f3b58edeb028296142f30"}
INPUTS = {71:"9ca555a81daeb4bc4d208fe8d29bf972a648dd1eddd98a205b7ae65b330b3aeb",
          83:"414c120cd1e6f5f3eb8bc57eccdcdcacd6002ed456993a4c5dd570ef4ebb150b"}
VARIANTS = ("original","jitter_3","jitter_8","random","place","partial","collision","shift")
ROLL = ("original/B","jitter_3/A","jitter_3/B","jitter_3/C","jitter_8/A","jitter_8/B",
        "jitter_8/C","random/A","random/B","place/B")


def archive(seed):
    directory = old.REPORT/f"seed{seed}"
    trace = (directory/"trace.jsonl").read_bytes()
    order = (directory/"order.json").read_bytes()
    require(sha256(trace).hexdigest() == old.PUBLISHED[seed] and
            sha256(order).hexdigest() == ORDERS[seed], "Historical evidence changed")
    cfg,*events = [json.loads(line) for line in trace.splitlines()]
    chunks = [e for e in events if e["kind"] == "chunk" and e["stage"] == "B"]
    units,_,links,_ = old.align(chunks,seed,"B")
    truth = {a:b for _,a,b,*_ in links}
    before = {e["row"]["case_id"]:e["row"] for e in events if e["kind"] == "free"
              and e["stage"] == "B"}
    variants = {r["order"]:r for r in json.loads(order)["results"] if r["delay"] == 8}
    return cfg,units,truth,before,variants


def check_config(cfg, archived):
    for k in ("projector","anchor","assets","calibration","basis","basis_sha","context",
              "context_sha","head_prompts","reference_sha","threads","shape","vocab","eos",
              "max_seconds","max_ticks","max_tokens","policy","params"):
        require(cfg[k] == archived[k], f"Configuration drift: {k}")
    files = archived["source"]["files"].copy()
    for name in ("episode_ab.py","stream_order.py"):
        files["tools/probes/"+name] = sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    historical = {**files, "tools/probes/episode_ab.py": ORIGINAL_DRIVER}
    require(cfg["source"]["files"] in (files, historical), "Live source drift")
    require(all(sha256((ROOT/p).read_bytes()).hexdigest()==v for p,v in files.items()),
            "Generator source changed")
    expected = [c for c in archived["cases"] if c["family"] in {"negative","idiom","unseen","foil"}]
    require(cfg["cases"] == expected and len(expected)==16, "Panel drift")
    return {c["key"]:c for c in expected}


def assignment(rows, ids):
    """Independent maximum-weight non-crossing matching on a single color axis."""
    claims = [i for i in ids if rows[i]["span"]]
    facts = [i for i in ids if not rows[i]["span"]]
    if len(ids)<8:
        # Maximal runs without gaps longer than eight, only isolated pairs.
        cuts = [0]+[k for k in range(1,len(ids)) if ids[k]-ids[k-1]>8]+[len(ids)]
        return [(a,b) for a in claims for b in facts if any(
                y-x==2 and set(ids[x:y])=={a,b} for x,y in zip(cuts,cuts[1:]))]
    # Score the saving vs dropping both observations. On ties, match,
    # then skip a claim, then skip a fact.
    best = [(0,[]) for _ in range(len(facts)+1)]
    for a in claims:
        prev, best = best, [(0,[])]
        for j,b in enumerate(facts,1):
            gain = 256-(a-b)**2
            choices = [(prev[j-1][0]+gain, prev[j-1][1]+[(a,b)]), prev[j],best[-1]]
            best.append(max(choices,key=lambda p:p[0]))
    return best[-1][1]


def verify_plan(trial, rows, *, at=114, cutoff=114, revise=None):
    """The synthetic context vocabulary is known only to the auditor and probe."""
    batch, = trial["batches"]
    require(batch["at"] == at and batch["cutoff"] == cutoff, "Window drift")
    if revise is None:
        revise = trial["stage"].endswith("/B")
    temporal, places = defaultdict(list), defaultdict(list)
    for i,r in rows.items():
        if r["status"] != "stored":
            continue
        if r["context"]:
            # The different prepositions are deliberately interchangeable.
            place = trial["units"][i-1].split(",")[0].split(" the ")[1]
            places[place].append(i)
        else:
            temporal[r["head"]].append(i)
    sets = {h:assignment(rows,ids) for h,ids in temporal.items()}
    total = sum(len(ids) for ids in temporal.values() if len(ids)>=8)
    used = sum(2*len(sets[h]) for h in temporal if len(temporal[h])>=8)
    coverage = used/total if total else 1.
    require(coverage == batch["coverage"], "Temporal coverage drift")

    def sign(a,b):
        return 1 if rows[a]["ids"][-1] == rows[b]["ids"][-1] else -1

    def predict(a):
        s = rows[a]["span"]
        for n in (3,2,1):
            for start in range(len(s)-n+1):
                key = s[start:start+n]
                evidence = [(h,sign(x,y)) for h,pairs in sets.items() if h != rows[a]["head"]
                            for x,y in pairs if any(rows[x]["span"][j:j+n]==key
                            for j in range(len(rows[x]["span"])-n+1))]
                if len({h for h,_ in evidence})>=3 and len({v for _,v in evidence})==1:
                    return evidence[0][1]
        return 0

    expected, swaps = [], []
    for track in sets.values():
        it = iter(range(len(track)))
        for i in it:
            a,b = track[i]
            if revise and i+1<len(track):
                c,d = track[i+1]
                votes = [predict(a),predict(c)]
                if (max(abs(a-d),abs(c-b))<=16 and any(votes) and
                        all(not v or sign(x,y)==v==-sign(x,z)
                            for v,x,y,z in [(votes[0],a,d,b),(votes[1],c,b,d)])):
                    swaps.append(dict(claims=[a,c],facts=[b,d],votes=votes))
                    expected.extend([[a,d],[c,b]])
                    next(it)
                    continue
            expected.append([a,b])
    require(batch["swaps"]==swaps, "Invalid cross-owner revision")
    groups, heads, center = [], set(), 0
    for a,b in sorted(expected,key=lambda p:(sum(p),p[0])):
        if not groups or rows[a]["head"] in heads or a+b-center>16:
            groups.append([])
            heads.clear()
        groups[-1].append([a,b])
        heads.add(rows[a]["head"])
        center = a+b
    scenes = []
    for i,pairs in enumerate(groups,1):
        status = ("fragmented" if coverage<.9 else "isolated"
                  if len(temporal)>=3 and len(pairs)==1 else "accepted")
        scenes.append(dict(kind="temporal",slot=i,pairs=pairs,status=status))
    for ids in places.values():
        tracks = defaultdict(list)
        for i in ids:
            tracks[rows[i]["head"]].append(i)
        pairs = [sorted(t,key=lambda i:not rows[i]["span"]) for t in tracks.values()
                 if len(t)==2 and sum(bool(rows[i]["span"]) for i in t)==1]
        scenes.append(dict(kind="context",slot=ids[0],pairs=pairs,
                           status="accepted" if pairs else "unresolved"))
    require(batch["episodes"]==scenes, "Invalid event boundary or context")
    edges = [p for s in scenes if s["status"]=="accepted" for p in s["pairs"] if min(p)<=cutoff]
    require(sorted(edges,key=max) == [[w["claim"],w["fact"]] for w in batch["writes"]],
            "Incorrect consolidation")
    used = [i for pair in edges for i in pair]
    unused = [i for i,r in rows.items() if r["status"]=="stored" and i not in used]
    require(len(used)==len(set(used)) and batch["discarded"]==[i for i in unused if i<=cutoff]
            and batch["retained"]==[i for i in unused if i>cutoff], "Unaccounted or reused event")
    return [(e["claim"],e["fact"],e) for e in batch["writes"]]


def replay_credit(trial, original, truth, variants, sensory=None):
    variant,mode = trial["stage"].split("/")
    reference = variants.get(variant,variants["random"])
    order = trial["order"]
    require(order == reference["input_order"] and len(order)==len(trial["events"])==114,
            "Permutation drift")
    rows = {r["at"]:r for r in trial["events"]}
    require(list(rows)==list(range(1,115)), "Incomplete timeline")
    for i,source in enumerate(order,1):
        text = trial["units"][i-1]
        r = rows[i]
        require(text.split(", ")[-1].lower()==original[source-1].lower(), "Body changed")
        if text.endswith("?"):
            require(r["status"]=="question" and "ids" not in r, "Question learned")
            continue
        ids = r["ids"]
        if sensory:
            reader,vec,axes,context = sensory
            require(reader.encode_text(text[:-1])==ids, "Token drift")
        start = ids.index(11)+1 if 11 in ids else 0
        body = ids[start:]
        if text.startswith("Music ") or " and " in text or "music plays" in text:
            require(r["status"]=="ignored", "Unexpected distractor credit")
            continue
        require(r["head"]==body[1] and r["span"]==body[3:-1], "Invalid head or span")
        if mode!="A":
            # For this frozen BPE vocabulary the only introductory stop
            # words used are By and the. Inside remains informative.
            ambient = sorted(set(ids[:max(start-1,0)]) - {262,2750})
            require(r["status"]=="stored" and r["context"]==ambient, "Context dropped")
        if sensory:
            if mode!="A":
                require(r["context"]==sorted(set(reader.clause_content_ids(ids[:max(start-1,0)]))),
                        "Context token error")
            positions = [j for j,t in enumerate(body) if reader.clause_content_ids([t])]
            heads = [j for j in positions[:-1] if float(vec(body[j+1]) @ context) >= .9]
            attrs = [j for j in positions if float((axes @ vec(body[j])).norm())>=.5]
            require(heads==[1] and attrs==[len(body)-1], "Incorrect sensory extraction")
    if mode=="A":
        require(not trial["batches"], "Baseline used episode decisions")
        updates = [(i,r["previous"],r) if r["fact_first"] else (r["previous"],i,r)
                   for i,r in rows.items() if r["status"]=="updated"]
        require([(order[a-1],order[b-1]) for a,b,_ in updates]==
                [(e["claim"],e["fact"]) for e in reference["edges"]], "Baseline drift")
    else:
        updates = verify_plan(trial,rows)
    stats, links = {}, []
    for a,b,w in updates:
        claim, fact = rows[a], rows[b]
        require(claim["head"]==fact["head"] and claim["span"] and not fact["span"],
                "Unaligned write")
        sign = 1 if claim["ids"][-1]==fact["ids"][-1] else -1
        require(.9 <= w["agreement"]*sign <= 1+1e-8, "Sign mismatch")
        if sensory:
            import torch
            cosine = float(torch.cosine_similarity(axes @ vec(claim["ids"][-1]),
                                                   axes @ vec(fact["ids"][-1]),dim=0))
            require(abs(cosine-w["agreement"])<1e-9, "Feedback mismatch")
        span = claim["span"]
        keys = list(dict.fromkeys(tuple(span[j:j+k]) for k in (1,2,3)
                                  for j in range(len(span)-k+1)))
        require(keys==[tuple(c["ids"]) for c in w["changes"]], "Fragment mismatch")
        for key,change in zip(keys,w["changes"],strict=True):
            n,weight = stats.pop(key,(0,0.))
            expected = weight+(sign-weight)/min(8,n+1)
            require(change["error"]==sign-weight and change["support"]==n+1
                    and change["weight"]==expected, "Incorrect plasticity")
            stats[key] = (n+1,expected)
        x,y = order[a-1],order[b-1]
        target = truth.get(x)
        wrong = None if target is None else original[y-1]!=original[target-1]
        links.append((trial["stage"],a,b,x,y,target,target==y,wrong,sign,
                      trial["units"][a-1],trial["units"][b-1]))
    memory = dict(version=1,rows=[[list(k),n,w] for k,(n,w) in stats.items()]) if stats else None
    require(memory==trial["memory"] and operators.memory_digest(memory)==trial["memory_sha"],
            "Memory not explained by evidence")
    eligible = {k:v for k,v in stats.items() if v[0]>=3 and abs(v[1])>=.65}
    active = {k:v for k,v in eligible.items() if not any(len(other)==len(k)+1 and n==v[0]
              and k in (other[1:],other[:-1]) for other,(n,_) in eligible.items())}
    result = dict(accepted=len(links), correct=sum(row[6] for row in links), expected=len(truth),
                  wrong_sign=sum(row[7] is True for row in links),
                  unscored=sum(row[7] is None for row in links), active=len(active))
    if mode!="A":
        batch, = trial["batches"]
        # Pairwise co-membership evaluates inferred scenes separately from
        # exact claim-fact links. Only the evaluator sees the original blocks.
        gold = set()
        for j in range(12):
            start = 2+9*j+int(j>0)
            endpoints = sorted(t for t in (*truth,*truth.values()) if start<=t<start+9)
            require(len(endpoints)==8,"Bad scene labels")
            gold.update(combinations(endpoints,2))
        predicted = set()
        for group in batch["episodes"]:
            if group["status"]=="accepted":
                predicted.update(combinations(sorted(order[t-1] for p in group["pairs"] for t in p),2))
        result.update(proposed=sum(len(g["pairs"]) for g in batch["episodes"]),
                      swaps=len(batch["swaps"]), coverage=batch["coverage"],
                      groups=sum(g["status"]=="accepted" for g in batch["episodes"]),
                      same_scene=dict(correct=len(predicted & gold), predicted=len(predicted),
                                      expected=len(gold)))
    return result,active,links


def check_read(row,case,active,vec=None):
    # Rebuild the effect map independently of Flat for these four
    # non-nested contrasts. check_trace separately verifies the matches.
    t = row["successor_trace"]
    raw = case["raw_ids"]
    pos = [i for i,x in enumerate(raw) if x in case["content_ids"]]
    effects = {}
    for match in t["operators"]:
        begin = pos[0]+match["start"]
        end = begin+len(match["ids"])
        effects.update(dict.fromkeys(range(begin,end),1))
        effects[end-1] = -1 if match["weight"]<0 else 1
    sign,negative = 1,set()
    for i,token in enumerate(raw[:pos[-1]]):
        if i in effects:
            sign *= effects[i]
        elif token in (290,475,13):  # and, but, period
            sign = 1
        if sign<0 and i in pos:
            negative.add(pos.index(i))
    return operators.check_trace(row,case,"B",active,vec,frames={},
                                 negated={"B":{case["family"]:negative}})


def table(header, rows):
    out = io.StringIO()
    writer = csv.writer(out,lineterminator="\n")
    writer.writerow(header.split())
    writer.writerows(rows)
    return out.getvalue()


def scene_chart(seed, trials, truth):
    """Show inferred groups against source scenes without using labels to train."""
    labels = {}
    endpoints = set(truth) | set(truth.values())
    for j in range(12):
        start = 2 + 9*j + int(j > 0)
        labels.update({i:j for i in range(start, start+9) if i in endpoints})

    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="1000" '
           'viewBox="0 0 960 1000" font-family="DejaVu Sans,sans-serif">',
           '<title>Состав восстановленных групп по исходным сценам</title>',
           '<rect width="960" height="1000" fill="#f3f6f9" rx="14"/>']

    def label(x, y, value, size=15, color="#183349", anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'fill="{color}">{value}</text>')

    label(30, 40, f"Какие реплики память объединила в эпизоды    /    seed {seed}", 23)
    label(30, 71, "Строка — группа памяти. Столбец — исходная сцена из восьми реплик.", 17)
    cases = (("jitter_3", "Сдвиг ±3"), ("jitter_8", "Сдвиг ±8"),
             ("place", "Перестановка с местом"), ("shift", "Подмена места у фактов"))
    for index, (name, title) in enumerate(cases):
        trial = trials[name+"/B"]
        batch, = trial["batches"]
        groups = []
        for g in batch["episodes"]:
            if g["status"] == "accepted":
                positions = [trial["order"][i-1] for pair in g["pairs"] for i in pair]
                row = sorted(labels[i] for i in positions if i in labels)
                if row:
                    groups.append(row)
        groups.sort(key=lambda row: sum(row)/len(row))
        x, y = 30 + 462*(index%2), 98 + 427*(index//2)
        svg.append(f'<rect x="{x}" y="{y}" width="438" height="412" rx="10" fill="#ffffff"/>')
        label(x+20, y+31, title, 19)
        order = trial["order"]
        hits = sum(truth.get(order[w["claim"]-1]) == order[w["fact"]-1] for w in batch["writes"])
        label(x+416, y+31, f"Пары {hits} / 48", 15, "#50667e", "end")
        for col in range(12):
            label(x+60+32*col, y+59, col+1, 13, "#50667e", "middle")
        step = min(27, 331//len(groups))
        for i, row in enumerate(groups):
            top = y+68 + step*i
            label(x+24, top+step//2+4, i+1, 13, "#50667e", "middle")
            for j in range(12):
                n = row.count(j)
                shade = ("#007767" if n == 8 else "#47658a" if n >= 5
                         else "#f5d6a4" if n else "#f1f5f9")
                left = x+45+j*32
                svg.append(f'<rect x="{left}" y="{top}" width="30" height="{step-2}" '
                           f'rx="3" fill="{shade}"/>')
                if n:
                    label(left+15, top+step//2+4, n, 14,
                          "#ffffff" if n >= 5 else "#603600", "middle")
    label(30, 978, "Группы упорядочены по среднему номеру исходной сцены. Отвлекающие реплики исключены.",
          15, "#50667e")
    return "\n".join(svg + ["</svg>", ""])


def check_rollouts(cfg, events, end, stages, cases, before, by_name, active, *,
                   reader=None, vec=None, identical=("original/B","place/B")):
    """Same audit of native readout and rollback for both acquisition protocols."""
    ticks,checks,answers,metrics = 0,0,[],{}
    records = iter(events)

    def take(kind,stage):
        e = next(records,None)
        require(e and (e["kind"],e["stage"])==(kind,stage),"Stage coverage")
        return e

    for stage in stages:
        freeze = take("freeze",stage)
        require(all(freeze[k]==by_name[stage][k] for k in ("memory","memory_sha"))
                and (freeze["state"]==cfg["fixed"])==(freeze["memory"] is None),"State mismatch")
        rows = []
        for k,c in cases.items():
            r = take("free",stage)["row"]
            require(r["case_id"]==k,"Question order")
            check_free(r,c,cfg,"induced",cfg["eos"])
            compare(before[k],r)
            if stage in identical:
                require(r==before[k],"Original response changed")
            if reader is not None:
                require(reader.decode_tokens(r["surface_ids"]).strip()==r["observed_output"],
                        "Surface drift")
            checks += check_read(r,c,active[stage],vec)
            ticks += r["physical_ticks"]
            rows.append(r)
            answers.append([stage,k,c["family"],c["prompt"],c["color"],r["observed_output"],
                            json.dumps(r["decision_ids"]),r["finish_reason"],r["exact_eos"],
                            c["gap"]+1,r["successor_trace"]["selected_lag"],r["physical_ticks"]])
        restore = take("restore",stage)
        require(restore["state"]==freeze["state"] and restore["cleared"]==cfg["fixed"]
                and restore["projector"]==cfg["projector"] and restore["ticks"]==ticks,
                "Restoration or tick drift")
        metrics[stage] = summarize(rows)
        metrics[stage]["by_family"] = dict(Counter(r["family"] for r in rows if r["exact_eos"]))
    require(next(records,None) is None and ticks==end["ticks"]<=cfg["max_ticks"], "Budget or tail drift")
    return ticks, checks, answers, metrics


def audit(directory, assets=None):
    raw = (directory/"trace.jsonl").read_bytes()
    learned = (directory/"learning.jsonl").read_bytes()
    cfg,*events,end = [json.loads(line) for line in raw.splitlines()]
    seed = cfg["seed"]
    require(cfg["kind"]=="config" and cfg["base"]==BASE and seed in INPUTS
            and sha256(learned).hexdigest()==cfg["learning_sha"], "Experiment identity")
    require(end["kind"]=="end" and end["restored"]==cfg["initial"]
            and end["release_permitted"] is False
            and end["swr_skipped_reason"]=="read_only_free_generation_no_sleep_requested",
            "Rollback failed")
    archived,original,truth,before,variants = archive(seed)
    cases = check_config(cfg,archived)
    trials = [json.loads(line) for line in learned.splitlines()]
    inputs = [[t["stage"],t["units"],t["order"],[e.get("ids") for e in t["events"]]] for t in trials]
    stages = [v+"/"+m for v in VARIANTS for m in ("ABC" if v in VARIANTS[:4] else "AB")]
    require([t["stage"] for t in trials]==stages and all(t["seed"]==seed for t in trials)
            and operators.fingerprint(inputs)==INPUTS[seed], "Training inputs changed")
    by_name = {t["stage"]:t for t in trials}
    sensory = vec = None
    if assets:
        import torch
        reader,vec = replay(cfg,cases,{"A":{k:before[k] for k in cases},
                                       "B":{k:before[k] for k in cases}},assets)
        sensory = (reader,vec,torch.tensor(cfg["basis"],dtype=torch.float64),
                   torch.tensor(cfg["context"],dtype=torch.float64))
    active,stats,links = {},{},[]
    for name,t in by_name.items():
        stats[name],active[name],edges = replay_credit(t,original,truth,variants,sensory)
        links.extend(edges)
    require(by_name["original/A"]["memory"] == by_name["original/B"]["memory"],
            "Clean baseline mismatch")
    for condition in VARIANTS[4:]:
        require(by_name[condition+"/A"]["memory"] == by_name["random/A"]["memory"],
                "Location control mismatch")
    ticks,checks,answers,metrics = check_rollouts(
        cfg, events, end, ROLL, cases, before, by_name, active,
        reader=reader if assets else None, vec=vec)
    # The unmodified published transcript predates the shared native harness.
    # Any other transcript must match the complete current source.
    require(sha256(raw).hexdigest() == PUBLISHED[seed] or (
        cfg["source"]["runtime_source_sha256"] == source_digest() and
        all(sha256((ROOT/p).read_bytes()).hexdigest() == h
            for p,h in cfg["source"]["files"].items())), "Live source drift")
    summary = dict(seed=seed, trace_sha256=sha256(raw).hexdigest(), learning_sha256=cfg["learning_sha"],
                   previous=old.PUBLISHED[seed], links=stats, metrics=metrics, answers=len(answers),
                   ticks=ticks, signed_checks=checks, restored=end["restored"], projector=cfg["projector"])
    return {"scenes.svg":scene_chart(seed, by_name, truth),
            "summary.json":json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+"\n",
            "links.csv":table("stage claim fact source_claim source_fact expected matched wrong_sign "
                              "sign claim_text fact_text",links),
            "answers.csv":table("stage case family prompt expected output decision_ids finish "
                                "exact_eos target_lag selected_lag ticks",answers)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories",type=Path,nargs="*")
    parser.add_argument("--assets",type=Path)
    parser.add_argument("--write",action="store_true",help="Create derived files in a fresh run")
    args = parser.parse_args()
    for directory in args.directories or [REPORT/f"seed{s}" for s in INPUTS]:
        files = audit(directory,args.assets)
        data = json.loads(files["summary.json"])
        if not args.directories:
            require(directory.name==f"seed{data['seed']}","Seed directory mismatch")
        for name,value in files.items():
            dest = directory/name
            if args.write:
                with dest.open("x", encoding="utf-8",newline="") as out:
                    out.write(value)
            else:
                require(dest.read_bytes()==value.encode(),f"Derived evidence drift {name}")
        print(data["seed"],data["answers"],"answers",data["ticks"],"ticks",
              data["signed_checks"],"signed reads")
        for name,r in data["links"].items():
            print(name, r["correct"], "correct of", r["accepted"], "accepted,",
                  r["wrong_sign"],"wrong sign, exact+EOS",data["metrics"].get(name,{}).get("exact_eos"))


if __name__ == "__main__":
    main()
