"""Audit which participant IDs actually reached the nonconstant phase sites."""
from pathlib import Path
import sys
import json
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from voice_relation_forms import cases,parallel
from rescore_population_credit import load,require,select


def audit(folder,n):
    log=load(folder,f"forms{n}")
    spec,=select(log,"spec")
    train=load(folder,f"relations{n}")
    teacher,=select(train,"spec")
    fitted,=select(train,"fitted",arm="ac_bd")
    require(spec["projector"]==fitted["projector"] and spec["seed"]==n and
            spec["active"]==[1,3,8] and spec["parent"]==log[-1]["parent"],"Wrong profile")
    names=teacher["names"]
    events={text for examples in parallel() for pair in examples for text in pair}
    out={}
    original=[]
    for arm in ("before","after"):
        rows=select(log,"free",arm=arm)
        hit=[]
        for i,(r,(prompt,text)) in enumerate(zip(rows,cases(),strict=True)):
            event=prompt.split(". ")[0]+"."
            require(event not in events and (prompt,text,i)==(r["prompt"],r["expected"],r["index"]),
                    "Overlapping lesson or wrong prompt")
            expected=names[text[:-1]]
            require(r["target"]==expected and r["exact"]==(r["ids"]==[expected,13,50256])==
                    (r["answer"]==text and r["finish"]=="learned_eos"),"Invalid response")
            trace=r["trace"]
            src,dst=trace["original"],trace["moved"]
            if arm=="before":
                original.append(src)
            require(src==original[i] and src[src.index(13):]==dst[dst.index(13):],
                    "Changed question")
            sites=[j+trace["offset"] for j in spec["active"]]
            require(trace["observed"]==[dst[j] if 0<=j<len(dst) else None for j in sites],
                    "Wrong active sites")
            participants=[x for x in src[:src.index(13)] if x in names.values()]
            if " received " in event:
                participants.reverse()
            require(len(participants)==2 and expected in participants,"Missing participant")
            hit.append(trace["observed"][:2]==participants)
        scores={}
        for subset,index in {"familiar":[0,1,14,15],"diagnostic":range(2,6),
                             "further":range(6,14),"all":range(16)}.items():
            scores[subset]=dict(n=len(index),both_sites=sum(hit[i] for i in index),
                                full=sum(rows[i]["exact"] for i in index))
        scores["errors"]=[dict(prompt=r["prompt"],answer=r["answer"],expected=r["expected"])
                          for r in rows if not r["exact"]]
        out[arm]=scores
    return out


if __name__=="__main__":
    d=Path(sys.argv[1])
    summary={n:audit(d,n) for n in (42,43)}
    with (d/"forms.json").open("x",encoding="utf-8") as file:
        json.dump(summary,file,indent=2,allow_nan=False)
    print(json.dumps(dict(stage="checked",seeds=list(summary))))
