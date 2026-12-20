"""Report four whole trajectories and the unseen relation within each single-lesson profile."""
from pathlib import Path
from collections import Counter
import json
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from voice_relation_transfer import schedule, ARMS
from rescore_voice_cells import load,require,select,choice


def audit(folder,n):
    log=load(folder,f"transfer{n}")
    train=load(folder,f"relations{n}")
    base,=select(train,"spec")
    spec,=select(log,"spec")
    ids=base["ids"]
    require(ids==spec["ids"] and base["parent"]==spec["parent"]==log[-1]["parent"]
            and base["correction"]==spec["correction"] and spec["seed"]==n,"Profile drift")
    cases=schedule()
    require(len({t["prompt"] for t in cases})==16 and len({t["event"] for t in cases})==8,
            "Incomplete series")
    for k in ("giver","receiver","expected"):
        require(sorted(Counter(t[k] for t in cases).values())==[4]*4,"Name imbalance")
    previous={t["prompt"].split(". ")[0]+"." for logname,stage in (
        (f"mixed_separate{n}","free"),(f"free_joint{n}","free"),(f"relations{n}","lesson"),
        (f"record{n}","onset")) for t in select(load(folder,logname),stage)}
    require(not any(t["event"] in previous for t in cases),"Reused scene")
    out={}
    starts=set()
    require([r["arm"] for r in select(log,"branch")]==list(ARMS),"Unexpected arm")
    for arm in ARMS:
        b,=select(log,"branch",arm=arm)
        ref=base if arm=="separate" else select(train,"fitted",arm=arm)[0]
        require(b["projector"]==ref["projector"],"Different training or wrong branch")
        rows=select(log,"free",arm=arm)
        starts.add(rows[0]["raster"])
        for j,(r,t) in enumerate(zip(rows,cases,strict=True)):
            name=t["receiver"] if t["recipient"] else t["giver"]
            target=base["names"][name]
            pair=set((t["giver"],t["receiver"]))
            group=("ac" if pair=={"Alice","Carol"} else "bd" if pair=={"Bob","David"} else "old")
            require(t["group"]==group and (j,t["prompt"],name+".",target)==
                    (r["index"],r["prompt"],r["expected"],r["target"]),"Wrong item")
            require(r["exact"]==(r["ids"]==[target,13,50256])==
                    (r["answer"]==r["expected"] and r["finish"]=="learned_eos"),"Mismatch")
            require((r["event_present"] and r["ids"] and r["ids"][0]==choice(r["scores"],ids))
                    or (not r["event_present"] and not r["ids"]),"Unexpected decoding")
        out[arm]={group:sum(r["exact"] for r,t in zip(rows,cases) if group==t["group"])
                  for group in ("old","ac","bd")}
        out[arm].update(n=len(rows),full=sum(r["exact"] for r in rows),
                        silent=sum(not r["event_present"] for r in rows),
                        intrusions=sum(r["answer"] not in (t["giver"]+".",t["receiver"]+".")
                                       for t,r in zip(cases,rows)),
                        both=sum(all(r["exact"] for t,r in zip(cases,rows) if t["scene"]==j)
                                 for j in range(8)))
    require(len(starts)==1,"Unmatched starts")
    return out


if __name__=="__main__":
    d=Path(sys.argv[1])
    summary={n:audit(d,n) for n in (42,43)}
    with (d/"transfer.json").open("x",encoding="utf-8") as file:
        json.dump(summary,file,indent=2,allow_nan=False)
    print(json.dumps(dict(stage="checked",seeds=list(summary))))
