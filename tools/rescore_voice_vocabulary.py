"""Audit exposure and A/B vocabulary transfer, including paired forgetting."""
from pathlib import Path
import json
import sys
from collections import Counter
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from rescore_voice_exploration import audit_growth
from rescore_voice_active import audit,decisions,verify_rows
from voice_vocabulary import PEOPLE8,SOURCES,lessons,test_new as new_cases
from voice_curriculum import evaluation
from rescore_population_credit import load,require,select


def compare(before,after):
    pairs=list(zip(before,after,strict=True))
    require(all(a["prompt"]==b["prompt"] and a["gold"]==b["gold"] for a,b in pairs),"Unpaired retention")
    return dict(n=len(pairs),prior=sum(a["exact"] for a,b in pairs),
                retained=sum(a["exact"] and b["exact"] for a,b in pairs),
                lost=[a["prompt"] for a,b in pairs if a["exact"] and not b["exact"]],
                gained=[a["prompt"] for a,b in pairs if b["exact"] and not a["exact"]])


def audit_extension(d,n):
    audit_growth(d,n)
    tokens=audit(d,n)["tokens"]
    jobs=load(d,f"grow{n}")
    spec,=select(jobs,"extend")
    before=load(d,f"plus_repair{n}")
    source,=select(before,"spec")
    ids=spec["ids"]
    require(ids[:-2]==source["ids"] and len(set(ids))==len(ids)==15 and
            spec["source"]==source["projector"] and spec["shape"][1]==len(ids),"Vocabulary drift")
    tokens.update(zip(PEOPLE8[-2:],ids[-2:],strict=True))
    require(spec["people"]==[tokens[w] for w in PEOPLE8] and spec["after"]["nullity"]==2
            and spec["before"]["completed"]==spec["after"]["completed"] and
            spec["gains"]=={"links":[2,2],"island":[1,1]} and spec["selected"]=="links",
            "Wrong identity expansion")
    taught={frozenset(PEOPLE8[i] for i in pair) for edges in SOURCES.values() for pair in edges}
    prior=select(before,"free")
    prior=[r for r in prior if not r["group"].startswith("challenge")]
    original=[(g,j,p,a) for g,items in evaluation() for j,(p,a) in enumerate(items)]
    new=[(g,j,p,a) for g,items in new_cases() for j,(p,a) in enumerate(items)]
    require(len(new)==16 and all(frozenset((a.split()[0],a[:-1].split()[-1])) not in taught
                               for _,_,p,a in new),"Lexical test leakage")
    summary={"selected":spec["selected"]}
    supports=set()
    observed=select(jobs,"observed")
    require(len(observed)==16,"Incomplete lessons")
    first={r["group"]:r["detail"][0]["raster"] for r in prior if r["index"]==0}
    for arm in SOURCES:
        support=Counter(dict(zip(ids,spec["old_support"]+[0,0],strict=True)))
        for key,pair,items in lessons(arm):
            event,=select(observed,"observed",uid=key)
            gold=[[tokens[w] for w in a[:-1].split()]+[13,50256] for p,a in items]
            require(event["pair"]==[tokens[w] for w in pair] and event["targets"]==gold and
                    event["views"]==[list(v) for v in items] and all(event["observed"]) and
                    event["flags"]==[True]*14 and all(event["ticks"]),"Missing teaching evidence")
            support.update(sum(gold,[]))
        commit,=select(jobs,"commit",arm=arm)
        require(commit["support"]==[support[i] for i in ids] and commit["after"]["rank"]==
                spec["after"]["rank"]+spec["gains"][arm][0],"Wrong exposure")
        supports.add(tuple(commit["support"]))
        raw=load(d,f"vocab_{arm}{n}")
        meta,=select(raw,"spec")
        require(meta["ids"]==ids and meta["seed"]==n and meta["arm"]==arm and
                meta["cfg"]==source["cfg"] and meta["projector"]==commit["projector"] and
                meta["parent"]==source["parent"]==raw[-1]["parent"] and meta["coverage"]==commit["after"]
                and meta["beam"]==meta["branch"]==1 and not meta["ngrams"] and meta["max_tokens"]==10,
                "Unmatched evaluation")
        free=select(raw,"free")
        for r in free:
            if r["index"]==0:
                raster=r["detail"][0]["raster"]
                require(first.setdefault(r["group"],raster)==raster,"Unmatched initial event")
        result=verify_rows(free,original+new,ids,tokens)
        added=free[len(original):]
        result["new"]=decisions(added)
        result["retention"]=compare(prior,free[:len(original)])
        result["new_names"]={}
        for pos in (0,4):
            cases=[r for r in added if r["gold"][pos] in ids[-2:]]
            result["new_names"][pos]={"count":len(cases),
                "correct":sum(r["ids"][pos:pos+1]==r["gold"][pos:pos+1] for r in cases),
                "whole":sum(r["exact"] for r in cases)}
        summary[arm]=result
    require(len(supports)==1,"Mismatched token budgets")
    return summary


if __name__=="__main__":
    d=Path(sys.argv[1])
    summary={n:audit_extension(d,n) for n in (42,43)}
    payload=json.dumps(summary,indent=2,allow_nan=False)
    with (d/"lexical.json").open("x",encoding="utf-8") as file:
        file.write(payload)
    print(json.dumps(dict(stage="checked",seeds=list(summary))))
