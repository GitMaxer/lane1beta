"""Independent recount of the saved onset interventions and full trajectories. No Torch."""
import json
from pathlib import Path
import sys
import math
from statistics import mean

sys.path.insert(0,str(Path(__file__).parent.resolve()))
from rescore_voice_cells import load, require, select, fixed, choice
from run_voice_voltage import heldout


def fixed_summary(log,refs):
    ids=log[-1]["ids"]
    result={}
    for arm in dict.fromkeys(r["arm"] for r in select(log,"paired")):
        result[arm]=fixed(select(log,"paired",arm=arm),ids,refs)
    return result


def free_summary(rows,ref,ids):
    require(len(rows)==len(ref) and len({r["prompt"] for r in rows})==len(rows),"Missing free rows")
    targets=[r["target"] for r in rows]
    nll=[]
    exact=[]
    changed=[]
    for r,old in zip(rows,ref,strict=True):
        target=r["target"]
        scores=r["scores"]
        require((r["prompt"],r["expected"],r["target"])==(old["prompt"],old["expected"],old["target"])
                and r["ids"][0]==choice(scores,ids), "Different order, goal or argmax")
        success=r["answer"]==r["expected"] and r["finish"]=="learned_eos"
        require(success==r["exact"], "Full text and token completion disagree")
        exact.append(success)
        if success!=old["exact"]:
            changed.append(dict(prompt=r["prompt"],old=old["answer"],new=r["answer"],correct=success))
        high=max(scores)
        nll.append(math.log(sum(math.exp(x-high) for x in scores))+high-scores[ids.index(target)])
    s=dict(n=len(rows),full=sum(exact),first=sum(r["ids"][0]==t for r,t in zip(rows,targets,strict=True)),
           nll=mean(nll),wins=sum(r["correct"] for r in changed),
           losses=sum(not r["correct"] for r in changed),changes=changed)
    if "current" in rows[0]:
        s["coverage"]=sum(r["coverage"] for r in rows)
        for ctrl in ("current","rotate","past"):
            alt=[choice(r[ctrl],ids) for r in rows]
            s[ctrl]=dict(changes=sum(a!=r["ids"][0] for a,r in zip(alt,rows,strict=True)),
                         correct=sum(a==b for a,b in zip(alt,targets,strict=True)))
    return s


def analyze(folder,n):
    refs=select(load(folder.parent/"voice_population_credit",f"fork{n}"),"fork")
    base=[dict(r["source"],scores=r["source"]["address"]["scores"],exact=r["source"]["full"]) for r in refs]
    data=load(folder,f"fit{n}")
    product=load(folder,f"product{n}")
    joint=load(folder,f"joint{n}")
    ids=data[-1]["ids"]
    require(product[-1]["ids"]==joint[-1]["ids"]==ids and
            select(product,"calibration")==select(joint,"calibration"),"Calibration drift")
    reports={"fit":data,"product":product,"joint":joint}
    result=dict(paired={k:fixed_summary(v,refs) for k,v in reports.items()},
                geometry={k:{r["arm"]:r["contrast_repeat"] for r in select(v,"geometry")}
                          for k,v in reports.items()})
    result["timing"]={}
    for group,count in (("cold",16),("warm",16),("source",32),("donor",32)):
        observed=[r for r in select(data,"timing") if r["tag"].startswith(group+"_")]
        require(len(observed)==count and all(r["routed"]==r["now"]+r["past_only"]+r["neither"]
                for r in observed),"Invalid timing count")
        result["timing"][group]=dict(
            **{key:sum(r[key] for r in observed) for key in ("routed","now","past_only","prior","neither")},
            current=sum(r["norms"]["carrier_current"]>0 for r in observed),
            intact=sum(r["norms"]["carrier_intact"]>0 for r in observed))
    refnew=select(load(folder,f"free_original{n}"),"free")
    prompts={r["prompt"] for r in select(load(folder,f"record{n}"),"onset")}
    fresh=heldout(json.loads(Path(__file__).with_name("voice_trace_holdout.json").read_text()),prompts)
    require([(r["prompt"],r["expected"]) for r in fresh]==[(r["prompt"],r["expected"]) for r in refnew],
            "New questions were not followed")
    mapping={"native":(data,"native_stream"),"carrier_intact":(data,"carrier_intact_stream"),
             "contact_intact":(data,"contact_intact_stream"),"product":(product,"intact"),
             "joint":(joint,"intact"),"joint_native":(joint,"native")}
    result["free"]={}
    for arm in ["original",*mapping]:
        log=load(folder,f"free_{arm}{n}")
        spec,=select(log,"spec")
        require(spec["ids"]==ids and spec["seed"]==n and spec["arm"]==arm,"Profile mismatch")
        if arm in mapping:
            training,tag=mapping[arm]
            fit,=select(training,"fit",arm=tag)
            require(spec["projector"]==fit["hash"],"Unverified learning")
        rows=select(log,"free")
        require(len(rows)==(24 if arm=="original" else 56),"Incomplete run")
        old=base if arm=="original" else rows[:32]
        new=rows[-24:]
        for j in (0,8,16):
            require(new[j]["raster"]==refnew[j]["raster"] and
                    new[j]["unchanged"]==refnew[j]["unchanged"], "Unmatched initial state")
        s=dict(original=free_summary(old,base,ids),fresh=free_summary(new,refnew,ids))
        s["fresh"]["both"]=sum(new[j]["exact"] and new[j+1]["exact"] for j in range(0,24,2))
        s["fresh"]["direct"]=sum(r["exact"] for r in new[:12])
        s["fresh"]["inverse"]=sum(r["exact"] for r in new[12:])
        result["free"][arm]=s
    return result


if __name__=="__main__":
    d=Path(sys.argv[1])
    summary={n:analyze(d,n) for n in (42,43)}
    with (d/"summary.json").open("x",encoding="utf-8") as file:
        json.dump(summary,file,indent=2,allow_nan=False)
    print(json.dumps(dict(stage="checked",seeds=list(summary))))
