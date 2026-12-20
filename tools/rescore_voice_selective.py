"""Audit old survival, unseen transfers, both directions, and order stability."""
from pathlib import Path
import json
import sys
from collections import Counter
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from rescore_voice_active import audit,decisions,verify_rows
from rescore_voice_vocabulary import compare
from rescore_population_credit import load,require,select
from voice_curriculum import evaluation
from voice_vocabulary import test_new as new_scenes
from voice_selective_data import NAMES,mixed,references,lexical_lessons


def plan(schedule):
    return [(g,j,p,a) for g,items in schedule for j,(p,a) in enumerate(items)]


def coverage(d,n,extended):
    old=d.parent/"voice_active_experience"
    tokens=audit(old,n)["tokens"]
    extension,=select(load(old,f"grow{n}"),"extend")
    ids=extension["ids"]
    tokens.update(zip(NAMES[6:8],ids[-2:],strict=True))
    training=set()
    bank=load(d,f"anchors{n}")
    qualified=[]
    for row,(uid,pair,items) in zip(select(bank,"observed"),references(),strict=True):
        expected=[[tokens[w] for w in a[:-1].split()]+[13,50256] for _,a in items]
        require(uid==row["uid"] and expected==row["targets"] and row["views"]==[list(v) for v in items]
                and all(row["observed"])==all(row["flags"]),"Reference drift")
        if all(row["flags"]):
            qualified.append(uid)
        training.update(p for p,a in items)
    project,=select(load(d,"project"),"commit",seed=n)
    require(project["accepted"]==qualified and len(qualified)*14==project["observed"],"Wrong mask")
    if extended:
        growth=load(d,f"grow{n}")
        meta,=select(growth,"spec")
        require(meta["source"]==project["projector"] and meta["ids"][:len(ids)]==ids
                and len(set(meta["ids"]))==len(meta["ids"])==19,"Damaged vocabulary")
        ids=meta["ids"]
        counts=Counter(dict(zip(ids[:15],select(load(old,f"grow{n}"),"commit",arm="links")[0]["support"],
                               strict=True)))
        observed=select(growth,"observed")
        keep=[]
        for i in range(0,len(observed),2):
            chunk=observed[i:i+2]
            require(len(chunk)==2 and chunk[0]["pair"]==chunk[1]["pair"],"Wrong lexical pair")
            if all(all(e["flags"]) for e in chunk):
                keep.extend(e["uid"] for e in chunk)
        for row,(uid,participants,items) in zip(observed,lexical_lessons(),strict=True):
            require(uid==row["uid"] and row["views"]==[list(v) for v in items],"Drifted lesson")
            for (_,a),targets in zip(items,row["targets"],strict=True):
                require(targets[-2:]==[13,50256],"Suffix")
                for word,tok in zip(a[:-1].split(),targets[:-2],strict=True):
                    require(tokens.setdefault(word,tok)==tok,"BPE drift")
                if uid in keep:
                    counts.update(targets)
            training.update(p for p,a in items)
        require(select(growth,"support")[0]["accepted"]==keep,"Mismatched inclusion")
        for arm in ("growing","plain"):
            require(select(growth,"commit",arm=arm)[0]["support"]==[counts[t] for t in ids],
                    "Unmatched counts")
    require(set(tokens.values())==set(ids)-{13,50256},"Incomplete lexical map")
    return ids,tokens,training


def score_mixed(rows):
    by_order={}
    failures=Counter()
    for r in rows:
        mode=r["group"].split("_")[0]
        require((r["prompt"],mode) not in by_order,"Repeated item")
        by_order[r["prompt"],mode]=r
        if not r["exact"]:
            j=next(i for i,t in enumerate(r["gold"]) if r["ids"][i:i+1]!=[t])
            failures[j]+=1
    pairs=[(r,by_order[p,"reverse"]) for (p,g),r in by_order.items() if g=="forward"]
    require(len(pairs)==32 and len(rows)==64,"Missing paired order")
    def metrics(examples):
        return dict(n=len(examples),full=sum(e["exact"] for e in examples),
                    first=sum(e["gold"][0:1]==e["ids"][0:1] for e in examples),
                    verb=sum(e["gold"][1:2]==e["ids"][1:2] for e in examples),
                    second=sum(e["gold"][4:5]==e["ids"][4:5] for e in examples))
    result=dict(both_correct=sum(a["exact"] and b["exact"] for a,b in pairs),
                both_identical=sum(a["ids"]==b["ids"] for a,b in pairs),
                first_mismatch=dict(failures),finish=dict(Counter(r["finish"] for r in rows)),
                forward=metrics([a for a,b in pairs]),reverse=metrics([b for a,b in pairs]),
                all=metrics(rows))
    loan=lambda r: r["expected"].split()[1] in ("borrowed","lent")
    new=lambda r: bool(set(NAMES[-2:]).intersection(r["expected"][:-1].split()))
    for flag in (0,1):
        for novel in (0,1):
            items=[r for r in rows if loan(r)==flag and new(r)==novel]
            require(len(items)==16,"Unbalanced lexical test")
            key=("loan" if flag else "give")+("_new" if novel else "_old")
            result[key]=metrics(items)
    return result


def compare_arms(d,n,arms,*,extended):
    old=d.parent/"voice_active_experience"
    ids,tokens,teaching=coverage(d,n,extended)
    old_plan=plan(evaluation())
    expected=plan(mixed()) if extended else old_plan+plan(new_scenes())
    require(not teaching.intersection(p for _,_,p,a in expected),"Prompt overlap")
    parent=load(old,f"plus_repair{n}")
    previous=select(parent,"free")[:len(old_plan)]
    common=select(parent,"spec")[0]
    starts={}
    output={}
    for arm in arms:
        folder=old if arm in ("links","protected") else d
        prefix="mixed_" if extended else "vocab_"
        free=load(folder,f"{prefix}{arm}{n}")
        spec,=select(free,"spec")
        if arm=="links":
            commit,=select(load(old,f"grow{n}"),"commit",arm=arm)
        elif arm=="protected":
            commit,=select(load(old,"contrasts"),"commit",seed=n)
        elif arm in ("plain","growing"):
            commit,=select(load(d,f"grow{n}"),"commit",arm=arm)
        else:
            job={"selective":"project","axis":"fit_axis_verified"}.get(arm,"fit_"+arm)
            commit,=select(load(d,job),"commit",seed=n)
        require(spec["ids"]==ids and spec["seed"]==n and spec["arm"]==arm and
                spec["projector"]==commit["projector"] and spec["parent"]==free[-1]["parent"]==common["parent"]
                and spec["cfg"]==common["cfg"] and spec["max_tokens"]==10 and
                spec["beam"]==spec["branch"]==1 and not spec["ngrams"],"Unmatched profile")
        rows=select(free,"free")
        for r in rows:
            if r["index"]==0:
                raster=r["detail"][0]["raster"]
                require(starts.setdefault(r["group"],raster)==raster,"Unmatched initial event")
        res=verify_rows(rows,expected,ids,tokens)
        if extended:
            output[arm]=score_mixed(rows)
        else:
            res["new"]=decisions(rows[len(old_plan):])
            res["retention"]=compare(previous,rows[:len(old_plan)])
            output[arm]=res
    return output


if __name__=="__main__":
    d=Path(sys.argv[1])
    choices={"selective":(False,["links","protected","selective"]),
             "mixed":(True,["plain","growing"]),
             "elastic":(False,["links","protected","selective","elastic"]),
             "elastic19":(True,["plain","growing","elastic19"]),
             "axis":(True,["plain","growing","axis"])}
    label=sys.argv[2]
    extended,arms=choices[label]
    result={n:compare_arms(d,n,arms,extended=extended) for n in (42,43)}
    payload=json.dumps(result,indent=2,allow_nan=False)
    with (d/f"{label}.json").open("x",encoding="utf-8") as file:
        file.write(payload)
    print(json.dumps(dict(stage="checked",arms=arms,seeds=list(result))))
