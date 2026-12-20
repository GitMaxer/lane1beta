"""Recompute paired, continuous and history-dependent outcomes from logs, without Torch."""
from pathlib import Path
import math
import sys
import json
from statistics import mean
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from rescore_population_credit import load, require, select, indexed


def choice(scores,ids):
    require(len(scores)==len(ids) and all(map(math.isfinite,scores)), "Vocabulary mismatch")
    return ids[scores.index(max(scores))]


def fixed(rows,ids,refs):
    require(len(rows)==len(refs)==32, "Not a complete fixed study")
    source=donor=both=transfers=distinct=all_transfers=0
    nll=[]
    for r,ref in zip(rows,refs,strict=True):
        a,b=r["target"],r["alternate_target"]
        require(r["tag"]==f"source_{ref['condition']}_{ref['index']}" and
                a==ref["source"]["target"] and b==ref["donor"]["target"] and a!=b,"Wrong contrast")
        i,j=ids.index(a),ids.index(b)
        s,t,u=r["scores"],r["alternate"],r["swap"]
        require(abs(r["total"]-(s[i]-s[j]-t[i]+t[j]))<1e-5 and
                abs(r["pop"]-(s[i]-s[j]-u[i]+u[j]))<1e-5, "Invalid gap or intervention")
        top,other,swap=(choice(v,ids) for v in (s,t,u))
        source+=top==a
        donor+=other==b
        both+=top==a and other==b
        transfers+=top==a and other==b==swap
        distinct+=top!=other
        all_transfers+=top!=other and other==swap
        for scores,goal in ((s,i),(t,j)):
            high=max(scores)
            nll.append(high-scores[goal]+math.log(sum(math.exp(x-high) for x in scores)))
    return dict(n=len(rows),source=source,donor=donor,both=both,transfers=transfers,
                distinct=distinct,all_transfers=all_transfers,nll=mean(nll),
                margin=mean(r["total"] for r in rows),population=mean(r["pop"] for r in rows))


def free(rows,refs,ids,baseline=False):
    index=indexed(rows)
    require(len({r['parent'] for r in rows if r["index"]==0})==1,"Unequal starts")
    result={}
    for side in ("source","donor"):
        full=first=gain=loss=changes=available=rotation=helped=harmed=0
        for ref in refs:
            old=ref[side]
            r=index[ref["condition"],ref["index"]][side]
            require((r["prompt"],r["target"],r["expected"])==
                    (old["prompt"],old["target"],old["expected"]),"Wrong question")
            correct=r["answer"]==r["expected"] and r["finish"]=="learned_eos"
            require(correct==r["full"],"Full score mismatch")
            full+=correct
            top=r["ids"][0]
            first+=top==r["target"]
            loss+=old["full"] and not correct
            gain+=correct and not old["full"]
            if not baseline:
                require(top==choice(r["scores"],ids), "Different first choice")
                removed=choice(r["without"],ids)
                changes+=removed!=top
                helped+=removed!=top==r["target"]
                harmed+=removed==r["target"]!=top
                available+=r["supported"]
                rotation+=choice(r["rotated"],ids)!=top
        result[side]=dict(n=len(rows),first=first,full=full,gains=gain,losses=loss)
        if not baseline:
            result[side].update(covered=available,removed_changes=changes,helped=helped,
                                harmed=harmed,rotated_changes=rotation)
    result["both"]=sum(r["source"]["full"] and r["donor"]["full"] for r in rows)
    prompt={r["source"]["prompt"]:r for r in rows}
    require(len(prompt)==32,"Expected distinct source prompts")
    flips=stable_correct=0
    for r in rows:
        twin=prompt[r["donor"]["prompt"]]
        require(twin["parent"]!=r["parent"] and twin["source"]["target"]==r["donor"]["target"],
                "Wrong cross-state comparison")
        flips+=twin["source"]["ids"][0]!=r["donor"]["ids"][0]
        stable_correct+=twin["source"]["full"] and r["donor"]["full"]
    result.update(state_flips=flips,stable_correct=stable_correct)
    return result


def summarize(folder,n):
    refs=select(load(folder.parent/"voice_population_credit",f"fork{n}"),"fork")
    captures=load(folder,f"record{n}")
    analysis=load(folder,f"analysis{n}")
    ids=analysis[-1]["ids"]
    require(captures[-1]["profile"]==analysis[-1]["seed"]==n,"Wrong seed")
    lesions=select(analysis,"attribution")
    require(len({r["tag"] for r in lesions})==len(lesions)==96,"Incomplete onset set")
    summary={}
    for key,count in (("cold",16),("warm",16),("source",32),("donor",32)):
        items=[r for r in lesions if r["tag"].startswith(key+"_")]
        require(len(items)==count,"Missing cohort")
        summary[key]=dict(n=count,mass_fraction=mean(r["mass_fraction"] for r in items),
                          **{k:sum(r[k] for r in items) for k in
                             ("fired","routed","direct","supported","rotatable")})
    arms=("native","cell","zone","rotate","zero","cell_to_rotate","cell_to_zero","cell_to_zone")
    paired={k:fixed(select(analysis,"paired",arm=k),ids,refs) for k in arms}
    native=free(refs,refs,ids,baseline=True)
    require(all(paired["native"][key]==native[key]["first"] for key in ("source","donor")),
            "Native replay changed")
    result=dict(sources=summary,geometry={r["arm"]:r for r in select(analysis,"geometry")},
                paired=paired,original=native)
    if (folder/f"free{n}.log").exists():
        trial=load(folder,f"free{n}")
        require(trial[-1]["seed"]==n and trial[-1]["projector"]==select(
                analysis,"fit",arm="cell")[0]["hash"],"Wrong profile")
        result["cell"]=free(select(trial,"episode"),refs,ids)
    return result


if __name__=="__main__":
    folder=Path(sys.argv[1])
    summary={str(n):summarize(folder,n) for n in (42,43)}
    require(all("cell" in s for s in summary.values()), "Missing generation")
    with (folder/"scores.json").open("x", encoding="utf-8") as file:
        json.dump(summary,file,indent=2,allow_nan=False)
    print(json.dumps(dict(stage="checked",seeds=list(summary))))
