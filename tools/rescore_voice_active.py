"""Re-score the active curriculum and autoregressive decisions without Torch."""
import sys
import math
import json
from pathlib import Path
from statistics import mean
from collections import Counter
sys.path.insert(0,str(Path(__file__).parent.resolve()))
sys.path.insert(0,str(Path(__file__).parents[1].resolve()))
from voice_curriculum import PEOPLE, RING, OFFERS, evaluation, material
from rescore_population_credit import load, require, select
from ziwago.cognition.language.experience import ActiveExperience


def decisions(rows):
    counts=Counter()
    errors=[]
    for r in rows:
        gold,ids=r["gold"],r["ids"]
        fail=next((i for i in range(len(gold)) if gold[i:i+1]!=ids[i:i+1]),None)
        counts["correct" if fail is None else str(fail)]+=1
        if not r["exact"]:
            errors.append({k:r[k] for k in ("prompt","expected","answer","finish")})
    first=sum(r["gold"][:1]==r["ids"][:1] for r in rows)
    both=sum(r["gold"][:1]==r["ids"][:1] and r["gold"][4:5]==r["ids"][4:5] for r in rows)
    nll=[r["first_nll"] for r in rows if r["first_nll"] is not None]
    return dict(n=len(rows),full=sum(r["exact"] for r in rows),first=first,identities=both,
                both_views=sum(a["exact"] and b["exact"] for a,b in zip(rows[::2],rows[1::2],strict=True)),
                second=sum(r["gold"][4:5]==r["ids"][4:5] for r in rows),
                errors=errors,first_mismatch=dict(counts),first_nll=mean(nll) if nll else None,
                nll_count=len(nll),silent=sum(r["finish"]=="no_mesh_event" for r in rows),
                repeated_name=sum(len(r["ids"])>4 and r["ids"][0]==r["ids"][4] for r in rows))


def verify_rows(rows,plan,ids,tokens):
    for r,(group,j,prompt,answer) in zip(rows,plan,strict=True):
        require((r["group"],r["index"],r["prompt"],r["expected"])==(group,j,prompt,answer),"Case drift")
        # Six content/punctuation IDs and EOS. Build from the verified teacher vocabulary.
        gold=[tokens[s] for s in answer[:-1].split()]+[13,50256]
        require(r["gold"]==gold and r["exact"]==(r["ids"]==gold)==
                (r["answer"]==answer and r["finish"]=="learned_eos"),"Invalid exact score")
        require(len(r["detail"])==len(r["ids"])+int(r["finish"]=="no_mesh_event"),"Lost decision")
        for i,step in enumerate(r["detail"]):
            s=step["scores"]
            require(len(s)==len(ids) and all(map(math.isfinite,s)),"Vocab reduction or nonfinite score")
            if i<len(r["ids"]):
                require(step["active"] and r["ids"][i]==ids[s.index(max(s))],"Choice drift")
        s=r["detail"][0]["scores"]
        top=max(s)
        r["first_nll"]=(math.log(sum(math.exp(x-top) for x in s))+top-s[ids.index(gold[0])]
                         if r["detail"][0]["active"] else None)
    return {tag:decisions([r for r in rows if tag=="all" or r["group"].startswith(tag)])
            for tag in ("novel","old","all")}


def audit(d,n):
    teach=load(d,f"teach{n}")
    controls=load(d,f"controls{n}")
    vocab,=select(teach,"vocabulary")
    ids=vocab["new"]
    require(ids[:len(vocab["old"])]==vocab["old"] and len(set(ids))==len(ids)==13,"Invalid extension")
    names=vocab["people"]
    offers={k:[(names[a],names[b]) for a,b in pairs] for k,pairs in OFFERS.items()}
    active=teach[-1]["selected"]
    require(select(teach,"decision")[0]["selected"]==active and
            select(controls,"decision")[0]["selected"]==active,"Different policies")
    seen=set()
    for _,_,pairs in material("seed"):
        for p,a in pairs:seen.add(p)
    tokens={}
    result={"selected":active}
    history=ActiveExperience(names)
    teacher=select(teach,"observed")+select(controls,"observed")
    require(len(teacher)==len({r["uid"] for r in teacher})==30,"Invalid lesson count")
    tapes={r["uid"]:r for r in teacher}
    for key in ["seed",*offers]:
        journal=ActiveExperience.from_state(history.state_dict())
        for uid,pair,views in material(key):
            row=tapes[uid]
            require(row["views"]==[list(t) for t in views] and all(row["flags"]) and
                    all(row["observed"]) and len(row["ticks"])==len(row["flags"])==14,
                    "Unbalanced or incomplete teaching")
            for (p,a),targets in zip(views,row["targets"],strict=True):
                require(targets[-2:]==[13,50256],"Teacher suffix")
                seen.add(p)
                for word,tid in zip(a[:-1].split(),targets[:-2],strict=True):
                    require(tokens.setdefault(word,tid)==tid,"BPE drift")
            require(row["pair"]==[names[PEOPLE.index(p)] for p in pair],"Identity drift")
            journal.observe(uid,row["pair"],observed=row["observed"],committed=True)
        record,=select(teach+controls,"commit",arm=key)
        require(record["after"]==json.loads(json.dumps(journal.stats())),"Ledger mismatch")
        if key=="seed":
            history=journal
            require(history.propose(offers)==active,"Selection could not be replicated")
            require(select(teach,"decision")[0]["gains"]==json.loads(json.dumps(history.gains(offers))),
                    "Wrong gain")
        result[key]=dict(rank=journal.stats()["rank"],support=record["support"],projector=record["projector"])
    require(set(tokens.values())==set(ids)-{13,50256},"Output vocabulary mismatch")
    require(len({tuple(result[k]["support"]) for k in offers})==1,"Unequal token budgets")
    plan=[(group,i,p,a) for group,items in evaluation() for i,(p,a) in enumerate(items)]
    require(not seen.intersection(p for _,_,p,_ in plan),"Teaching/test overlap")
    parent=set()
    first={}
    for arm in ["seed",*offers]:
        log=load(d,f"free_{arm}{n}")
        spec,=select(log,"spec")
        require(spec["projector"]==result[arm]["projector"] and spec["ids"]==ids and
                spec["seed"]==n and spec["arm"]==arm and spec["parent"]==log[-1]["parent"],"Profile drift")
        parent.add(spec["parent"])
        rows=select(log,"free")
        for r in rows:
            if r["index"]==0:
                require(first.setdefault(r["group"],r["detail"][0]["raster"])==r["detail"][0]["raster"],
                        "Different physiological start")
        result[arm].update(verify_rows(rows,plan,ids,tokens))
    require(len(parent)==1,"Different initial states")
    result["tokens"]=tokens
    return result


if __name__=="__main__":
    d=Path(sys.argv[1])
    summary={n:audit(d,n) for n in (42,43)}
    with (d/"active.json").open("x",encoding="utf-8") as file:
        json.dump(summary,file,indent=2,allow_nan=False)
    print(json.dumps(dict(stage="checked",seeds=list(summary))))
