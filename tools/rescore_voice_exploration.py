"""Audit continuation choices and free runs from captured JSON lines only."""
from collections import Counter
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from rescore_voice_active import audit,decisions,verify_rows
from rescore_population_credit import load,require,select
from voice_curriculum import challenge,evaluation,material,PEOPLE,OFFERS,views


def audit_growth(d,n):
    base=audit(d,n)
    tokens=base["tokens"]
    active=base["selected"]
    log=load(d,f"explore{n}")
    spec,=select(log,"spec")
    ids=spec["ids"]
    require(spec["initial"]==active and spec["projector"]==base[active]["projector"],
            "Unexpected starting profile")
    request,=select(log,"request")
    seen=set()
    for part in ("seed",active):
        seen.update(frozenset(p) for _,p,_ in material(part))
    expected={k:{frozenset(PEOPLE[i] for i in e) for e in opts}-seen for k,opts in OFFERS.items()}
    key,=[k for k in expected if expected[k]]
    added=[e for e in material(key) if frozenset(e[1]) in expected[key]]
    require(request["source"]==key and request["lessons"]==[e[0] for e in added]
            and {frozenset(pair) for pair in request["unseen"]}==
                {frozenset(tokens[s] for s in pair) for pair in expected[key]},"Wrong new relationships")
    require(all(g==[0,0] for g in select(log,"pool_exhausted")[0]["options"].values()),"Unexplored pool")
    probed={}
    for i in range(4):
        name=f"study_{i}"
        probed[name]=[(f"{name}_{j}",(PEOPLE[a],PEOPLE[b]),
                       views(a,b,"pen",when="Yesterday",inverse=i>=2,variant=bool(i%2)))
                      for j,(a,b) in enumerate(OFFERS["batch_a"])]
    rows=select(log,"observed")
    require(len(rows)==len({r["uid"] for r in rows})==len(added)+sum(map(len,probed.values())),
            "Wrong trial cardinality")
    data={r["uid"]:r for r in rows}
    forbidden=set()
    def verified(lessons):
        support=Counter()
        mistakes=[]
        for uid,pair,targets in lessons:
            r=data[uid]
            require(r["views"]==[list(v) for v in targets] and r["pair"]==[tokens[v] for v in pair]
                    and r["observed"]==[True,True],"Incorrect lesson")
            gold=[[tokens[w] for w in a[:-1].split()]+[13,50256] for _,a in targets]
            require(gold==r["targets"] and len(r["ticks"])==len(r["flags"])==14 and
                    all(r["flags"]) and all(r["ticks"]),"Missing teaching evidence")
            forbidden.update(p for p,_ in targets)
            for i,(p,t) in enumerate(zip(r["predictions"],sum(gold,[]),strict=True)):
                require(p in ids,"Missing prediction")
                if p!=t:
                    mistakes.append([uid,i//7,i%7,p,t])
                support[t]+=1
        return [support[t] for t in ids],mistakes
    extra,_=verified(added)
    trials={k:verified(exs) for k,exs in probed.items()}
    require(len({tuple(v) for v,_ in trials.values()})==1,"Unequal rehearsal budgets")
    errors={k:len(v) for k,(_,v) in trials.items()}
    selected=min(errors,key=lambda key:(-errors[key],key))
    easy=min(errors,key=lambda key:(errors[key],key))
    review,=select(log,"review")
    require(review==dict(stage="review",errors=errors,selected=selected,blocked=[],decisions_per_batch=42)
            and errors[selected]>0 and errors[easy]<errors[selected],"Review selection drift")
    require({x["arm"]:x["source"] for x in select(log,"applied")}=={"repair":selected,"easy":easy},
            "Unexpected correction")
    def add(a,b):
        return [x+y for x,y in zip(a,b,strict=True)]
    support=add(base[active]["support"],extra)
    arms={active:base[active]}
    for arm in ("expanded","repair","easy"):
        rec,=select(log,"commit",arm=arm)
        require(rec["support"]==(support if arm=="expanded" else add(support,trials[selected][0]))
                and rec["after"]["unseen_edges"]==4 and rec["ids"]==ids,"Wrong committed exposure")
        arms[arm]=rec
    plan=[(g,j,p,a) for g,items in evaluation() for j,(p,a) in enumerate(items)]
    alternate=[(g,j,p,a) for g,items in challenge() for j,(p,a) in enumerate(items)]
    require(not forbidden.intersection(p for _,_,p,_ in plan+alternate),"Study leakage")
    result=dict(review=review,mistakes={k:v for k,(_,v) in trials.items()},extra=extra)
    first={}
    for arm,record in arms.items():
        name="challenge_" if arm==active else "plus_"
        free=load(d,f"{name}{arm}{n}")
        cfg,=select(free,"spec")
        original=select(load(d,f"free_{active}{n}"),"spec")[0]
        require(cfg["projector"]==record["projector"] and cfg["ids"]==ids and
                cfg["seed"]==n and cfg["arm"]==arm and cfg["parent"]==original["parent"]==free[-1]["parent"]
                and cfg["cfg"]==original["cfg"] and cfg["max_tokens"]==10 and
                cfg["beam"]==cfg["branch"]==1 and not cfg["ngrams"],"Inconsistent start")
        entries=select(free,"free")
        if arm==active:
            entries=select(load(d,f"free_{active}{n}"),"free")+entries
        stats=verify_rows(entries,plan+alternate,ids,tokens)
        stats["challenge"]=decisions([r for r in entries if r["group"].startswith("challenge")])
        for r in entries:
            if r["index"]==0:
                raster=r["detail"][0]["raster"]
                require(first.setdefault(r["group"],raster)==raster,"Unmatched initial event")
        result[arm]=stats
    return result


if __name__=="__main__":
    d=Path(sys.argv[1])
    summary={n:audit_growth(d,n) for n in (42,43)}
    payload=json.dumps(summary,indent=2,allow_nan=False)
    with (d/"growth.json").open("x",encoding="utf-8") as file:
        file.write(payload)
    print(json.dumps(dict(stage="checked",seeds=list(summary))))
