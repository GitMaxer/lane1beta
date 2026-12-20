"""Audit the post-expansion intervention against a partner-matched control."""
from collections import Counter
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from rescore_voice_vocabulary import audit_extension,compare
from rescore_voice_active import audit,decisions,verify_rows
from voice_vocabulary import PEOPLE8,test_new as new_cases
from voice_partner import blind,study_pairs
from voice_curriculum import evaluation
from rescore_population_credit import load,require,select


def audit_partner(d,n):
    audit_extension(d,n)
    source=load(d,f"grow{n}")
    history=load(d,f"partner_teach{n}")
    original=load(d,f"vocab_links{n}")
    initial,=select(source,"commit",arm="links")
    request,=select(history,"request")
    people=select(source,"extend")[0]["people"]
    ids=initial["ids"]
    tokens=dict(zip(PEOPLE8,people,strict=True))
    tokens.update(audit(d,n)["tokens"])
    expected={str(people[i]):people[i-6] for i in [6,7]}
    require(request["gaps"]==expected and request["selected"]=="exchange" and
            request["source"]==initial["projector"],"Incorrect single-partner diagnosis")
    old=[(g,j,p,a) for g,items in evaluation() for j,(p,a) in enumerate(items)]
    new=[(g,j,p,a) for g,items in new_cases() for j,(p,a) in enumerate(items)]
    extra=[(g,j,p,a) for g,items in blind() for j,(p,a) in enumerate(items)]
    pairs=lambda rows:{frozenset((a.split()[0],a[:-1].split()[-1])) for _,_,p,a in rows}
    require(len(extra)==8 and len(pairs(extra))==2 and not pairs(extra)&pairs(old+new),
            "Prospective pairs must be new")
    first={r["group"]:r["detail"][0]["raster"] for r in select(original,"free") if r["index"]==0}
    summary={}
    supports=set()
    for arm,field in (("exchange","request"),("repeat","matched")):
        lessons=request[field]
        require(len(lessons)==2 and
                {frozenset(pair) for pair in lessons}=={frozenset((people[6],people[int(arm=="exchange")])),
                                                        frozenset((people[7],people[int(arm=="repeat")]))},
                "Wrong contacts")
        counts=Counter(dict(zip(ids,initial["support"],strict=True)))
        for key,pair,items in study_pairs(arm,lessons,people):
            event,=select(history,"observed",uid=key)
            gold=[[tokens[w] for w in a[:-1].split()]+[13,50256] for p,a in items]
            require(frozenset(pair) not in pairs(old+new+extra) and
                    event["views"]==[list(v) for v in items] and event["targets"]==gold and
                    event["observed"]==[True,True] and event["flags"]==[True]*14 and all(event["ticks"]),
                    "Lesson or separation drift")
            counts.update(sum(gold,[]))
        commit,=select(history,"commit",arm=arm)
        require(commit["support"]==[counts[t] for t in ids] and commit["before"]==initial["after"]
                and select(history,"recheck",arm=arm)[0]["gaps"]==({} if arm=="exchange" else expected),
                "Incorrect partner coverage")
        supports.add(tuple(commit["support"]))
        raw=load(d,f"partner_{arm}{n}")
        spec,=select(raw,"spec")
        base,=select(original,"spec")
        require(spec["projector"]==commit["projector"] and spec["seed"]==n and spec["arm"]==arm
                and spec["ids"]==ids and spec["cfg"]==base["cfg"] and spec["coverage"]==commit["after"]
                and spec["parent"]==base["parent"]==raw[-1]["parent"] and spec["max_tokens"]==10
                and spec["beam"]==spec["branch"]==1 and not spec["ngrams"],"Unmatched profile")
        free=select(raw,"free")
        for r in free:
            if r["index"]==0:
                raster=r["detail"][0]["raster"]
                require(first.setdefault(r["group"],raster)==raster,"Unmatched initial event")
        result=verify_rows(free,old+new+extra,ids,tokens)
        result["new"]=decisions(free[len(old):len(old+new)])
        result["blind"]=decisions(free[len(old+new):])
        prior=select(load(d,f"plus_repair{n}"),"free")[:len(old)]
        result["retention"]=compare(prior,free[:len(old)])
        summary[arm]=result
    require(len(supports)==1,"Mismatched token budgets")
    return summary


if __name__=="__main__":
    d=Path(sys.argv[1])
    summary={n:audit_partner(d,n) for n in (42,43)}
    payload=json.dumps(summary,indent=2,allow_nan=False)
    with (d/"partners.json").open("x",encoding="utf-8") as file:
        file.write(payload)
    print(json.dumps(dict(stage="checked",seeds=list(summary))))
