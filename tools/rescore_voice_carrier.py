"""Cross-check carrier, amplitude ablation, role pairing and the constrained W."""
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from rescore_voice_cells import load, select, require, fixed, free, choice


def evaluate(folder,n):
    refs=select(load(folder.parent/"voice_population_credit",f"fork{n}"),"fork")
    verify=load(folder,f"verify{n}")
    ids=verify[-1]["ids"]
    restrict=load(folder,f"restricted{n}")
    metrics={}
    for arm in ("restricted","old","full"):
        for suffix in ("","_removed"):
            k=arm+suffix
            metrics[k]=fixed(select(restrict,"paired",arm=k),ids,refs)
    reference=select(load(folder,f"analysis{n}"),"paired",arm="zone")
    checks=select(verify,"check")
    indexed={r["tag"]:r for r in checks}
    require(len(indexed)==len(checks)==96 and len(reference)==32, "Coverage drift")
    for r in reference:
        for tag,k in ((r["tag"],"scores"),(r["tag"].replace("source_","donor_"),"alternate")):
            require(indexed[tag]["exact"]==r[k], "Carrier changed original projection")
    groups={}
    for prefix in ("cold","warm","source","donor"):
        g=[r for r in checks if r["tag"].startswith(prefix+"_")]
        groups[prefix]=dict(n=len(g),max_change=max(v["magnitude_l2"] for v in g),
                         **{k:sum(choice(v[k],ids)!=choice(v["exact"],ids) for v in g)
                            for k in ("equal","all_senders")})
    run=load(folder,f"carrier_free{n}")
    require(run[-1]["projector"]==verify[-1]["W"] and run[-1]["seed"]==n,"Wrong carrier")
    pairs=select(run,"episode")
    summary=free(pairs,refs,ids)
    for side in ("source","donor"):
        summary[side]["equal_strength_changes"]=summary[side].pop("rotated_changes")
    repeated=select(load(folder,f"repeat{n}"),"free",arm="zone")
    previous={(r["condition"],r["index"]):r for r in repeated}
    for r in pairs:
        old=previous[r["condition"],r["index"]]
        require(all(r["source"][k]==old[k] for k in ("prompt","ticks","spikes","winners",
                    "ids","poles","answer","finish","full")),"Carrier free replay differs")
    return dict(control=groups,credit=metrics,update=select(restrict,"updates")[0],carrier=summary)


if __name__=="__main__":
    d=Path(sys.argv[1])
    output={n:evaluate(d,n) for n in (42,43)}
    with (d/"carrier.json").open("x", encoding="utf-8") as file:
        json.dump(output,file,indent=2,allow_nan=False)
    print(json.dumps(dict(stage="checked",seeds=list(output))))
