"""Cross-check label provenance, fixed-role exchanges and freely generated strings."""
import json
from pathlib import Path
import sys
from statistics import mean

sys.path.insert(0,str(Path(__file__).parent.resolve()))
from rescore_population_credit import load, require, select, indexed, compare
from rescore_voice_cells import fixed


def summarize(directory,seed):
    log=load(directory,f"repeat{seed}")
    base=load(directory.parent/"voice_population_credit",f"fork{seed}")
    anchors=select(base,"fork")
    ids=log[-1]["ids"]
    require(len(anchors)==32 and log[-1]["seed"]==seed,"Incompatible experiment")
    reference=indexed([dict(**r["source"],condition=r["condition"],index=r["index"])
                       for r in anchors])
    cell=indexed([dict(**r["source"],condition=r["condition"],index=r["index"])
                  for r in select(load(directory,f"free{seed}"),"episode")])
    summary={}
    calibration,=select(log,"calibration")
    require(len(calibration["gain"])==128 and all(0<=v<=1 for v in calibration["gain"])
            and len(calibration["shift_means"])==calibration["pairs"]-1
            and abs(mean(calibration["gain"])-calibration["gain_mean"])<1e-8,"Unexpected calibration")
    summary["training"]={k:v for k,v in calibration.items() if k not in ("stage","gain")}
    summary["training"]["null_mean"]=mean(calibration["shift_means"])
    analysis=load(directory,f"analysis{seed}")
    for arm in ("native","cell","zone","stable"):
        if arm in ("native","cell"):
            rows=reference if arm=="native" else cell
            rows={key:dict(r,first=r["ids"][:1]==[r["target"]]) for key,r in rows.items()}
        else:
            rows=indexed([r for r in select(log,"free",arm=arm) if r["condition"]!="shifted"])
        result=dict(regular=compare(rows,reference))
        shifted=select(log,"free",arm=arm,condition="shifted")
        require([r["index"] for r in shifted]==list(range(8)), "Incomplete shifted series")
        correct=both=flips=0
        for i,r in enumerate(shifted):
            key=("direct",(i+1)%8)
            old=rows[key]
            require((r["prompt"],r["expected"],r["target"])==(old["prompt"],old["expected"],old["target"]),
                    "Not the promised order")
            good=r["answer"]==r["expected"] and r["finish"]=="learned_eos"
            require(good==r["full"] and r["first"]==(r["ids"][:1]==[r["target"]]),"Inconsistent score")
            correct+=good
            both+=good and old["full"]
            flips+=r["ids"][0]!=old["ids"][0]
        result["order"]=dict(n=len(shifted),direct=sum(rows[("direct",i)]["full"] for i in range(8)),
                             shifted=correct,both=both,flips=flips)
        origin=log if arm in ("zone","stable") else analysis
        result["paired"]=fixed(select(origin,"paired",arm=arm),ids,anchors)
        geo,=select(origin,"geometry",arm=arm)
        result["geometry"]=geo
        summary[arm]=result
    ref_zone=fixed(select(analysis,"paired",arm="zone"),ids,anchors)
    require(summary["zone"]["paired"]==ref_zone,"Zone projection changed")
    return summary


if __name__=="__main__":
    d=Path(sys.argv[1])
    output={n:summarize(d,n) for n in (42,43)}
    with (d/"reliability.json").open("x", encoding="utf-8") as file:
        json.dump(output,file,indent=2,allow_nan=False)
    print(json.dumps(dict(stage="checked",seeds=list(output))))
