"""Audit exposure and held-out event membership from archived onset scores."""
from pathlib import Path
import sys
import json
from statistics import mean
from collections import Counter
import math
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from rescore_voice_cells import load,require,select,choice
from voice_relation_fit import MATCHINGS, lessons
from voice_role_coverage import coverage


def audit(folder,n,*,matched=False):
    log=load(folder,f"relations{n}")
    spec,=select(log,"spec")
    ids=spec["ids"]
    names=spec["names"]
    full=load(folder,f"joint{n}")
    base,=select(full,"fit",arm="intact")
    require(base["hash"]==spec["projector"] and n==spec["seed"],"Base mismatch")
    archive=select(load(folder,f"record{n}"),"onset")
    events={}
    by_id={tid:name for name,tid in names.items()}
    for r in archive:
        if r["tag"].startswith("cold_"):
            events.setdefault(r["prompt"].split(". ")[0],[]).append(by_id[r["target"]])
    require(len(events)==8,"Missing teaching views")
    graph=coverage(spec["columns"],events.values())
    require(graph["rank"]==3 and graph["augmenting"]==list(MATCHINGS["ac_bd"]),
            "The proposed lessons did not cover the graph")
    v,=graph["missing"]
    require(all(sum(p*q for p,q in zip(row,v))==0 for row in spec["previous"])
            and spec["base_rank"]==3,"Missing group contrast was not established")
    for arm,edges in MATCHINGS.items():
        rows=select(log,"lesson",arm=arm)
        require([(r["prompt"],r["answer"]) for r in rows]==list(lessons(edges)) and
                all(r["x"] and len(r["x"])==516 and all(map(math.isfinite,r["x"])) and
                    r["target"]==names[r["answer"][:-1]] for r in rows),
                "Incorrect or missing examples")
        counts=Counter(r["target"] for r in rows)
        measured,=select(log,"coverage",arm=arm)
        fit,=select(log,"fitted",arm=arm)
        require(counts==Counter({t:2 for t in names.values()})
                and [b+counts[i] for i,b in zip(ids,base["counts"])]==fit["counts"]
                and measured["rank"]==coverage(spec["columns"],list(events.values())+list(edges))["rank"],
                "Control imbalance")
    paired=select(full,"paired",arm="intact")
    existing={r["tag"]:r for r in archive}
    observed={r["tag"]:r for r in select(log,"onset")}
    require(len(observed)==64 and len(paired)==32,"Missing samples")
    out={"teaching_graph":graph}
    factors={name:1.0 for name in ("joint",*MATCHINGS,"ac_only","bd_only")}
    if matched:
        norms={r["arm"]:r["delta"] for r in select(log,"fitted") if r["arm"] in MATCHINGS}
        require(min(norms.values())>0,"Direction unavailable")
        for key in MATCHINGS:
            factors[key]=norms["ac_bd"]/norms[key]
    for arm,factor in factors.items():
        exact=[]
        group=[]
        intrusion=[]
        nll=[]
        for pair in paired:
            tag=pair["tag"]
            row=observed[tag]
            donor=observed[tag.replace("source_","donor_")]
            target={row["target"],donor["target"]}
            ac=target=={names["Alice"],names["Carol"]}
            require(ac or target=={names["Bob"],names["David"]},"Wrong evaluation pair")
            if (arm=="ac_only" and ac) or (arm=="bd_only" and not ac):
                continue
            correct=[]
            for r,key in ((row,"scores"),(donor,"alternate")):
                require(existing[r["tag"]]["prompt"]==r["text"] and
                        existing[r["tag"]]["target"]==r["target"] and
                        all(abs(a-b)<1.e-6 for a,b in zip(pair[key],r["scores"]["joint"],strict=True)),
                        "Onset replay differs")
                val=[x+factor*(y-x) for x,y in zip(r["scores"]["joint"],r["scores"][arm],strict=True)]
                pred=choice(val,ids)
                intrusion.append(pred not in target)
                correct.append(pred==r["target"])
                best=max(val)
                nll.append(math.log(sum(math.exp(x-best) for x in val))+best-val[ids.index(r["target"])])
                group.append(sum(val[ids.index(idx)]*(1 if idx in target else -1) for idx in names.values()))
            exact.append(sum(correct))
        out[arm]=dict(n=len(group),first=sum(exact),both=exact.count(2),nll=mean(nll),
                      intrusion=sum(intrusion),group_positive=sum(x>0 for x in group),group_gap=mean(group))
        if matched:
            out[arm]["multiplier"]=factor
    return out


if __name__=="__main__":
    d=Path(sys.argv[1])
    if sys.argv[2:] not in ([],["--matched"]):
        raise SystemExit("Expected folder [--matched]")
    matched=bool(sys.argv[2:])
    summary={n:audit(d,n,matched=matched) for n in (42,43)}
    with (d/("relation_norms.json" if matched else "relation_onsets.json")).open("x",encoding="utf-8") as file:
        json.dump(summary,file,indent=2,allow_nan=False)
    print(json.dumps(dict(stage="checked",seeds=list(summary))))
