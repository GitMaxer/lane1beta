"""Cross the two observations of each identical prompt under different histories."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from rescore_population_credit import load, require, select


def exchange(a, b):
    require(a["prompt"] == b["prompt"] and a["target"] == b["target"], "Not the same task")
    va,vb = a["address"], b["address"]
    ids = va["ids"]
    require(ids == vb["ids"] and a["coverage"] and b["coverage"], "Incompatible decision")
    winners = {}
    for name, keys in dict(base=(), population=("population",), transition=("transition",),
                           afferent_history=("current","history"),
                           sensory=("current","history","transition"), rate=("rate",),
                           all=tuple(va["blocks"])).items():
        logits = [sum((vb if k in keys else va)["blocks"][k]["logits"][j]
                      for k in va["blocks"]) for j in range(len(ids))]
        winners[name]=ids[logits.index(max(logits))]
    require((winners["base"],winners["all"])==(a["ids"][0],b["ids"][0]), "Wrong baseline")
    return winners


def inspect(folder, seed):
    data = select(load(folder,f"fork{seed}"), "fork")
    ref = {f["source"]["prompt"]:f for f in data}
    require(len(ref)==len(data)==len(set(f["donor"]["prompt"] for f in data))==32,"Unpaired")
    for f in data:
        prior = ref[f["donor"]["prompt"]]
        require(prior["condition"] == f["condition"] and prior["parent"]!=f["parent"], "Invalid history")
        a,b = prior["source"],f["donor"]
        for direction,(x,y) in enumerate(((a,b),(b,a))):
            yield dict(seed=seed,condition=f["condition"],index=f["index"],direction=direction,
                       ids=exchange(x,y),expected=x["target"],prompt=x["prompt"])


def summarize(rows):
    changed=[r for r in rows if r["ids"]["base"]!=r["ids"]["all"]]
    return dict(n=len(rows),different=len(changed),variants={k:dict(
        transfer=sum(r["ids"][k]==r["ids"]["all"] for r in changed),
        switch=sum(r["ids"][k]!=r["ids"]["base"] for r in rows),
        loss=sum(r["ids"][k]!=r["expected"]==r["ids"]["base"] for r in rows),
        gain=sum(r["ids"][k]==r["expected"]!=r["ids"]["base"] for r in rows))
        for k in rows[0]["ids"]})


if __name__=="__main__":
    d = Path(sys.argv[1])
    by={str(n):list(inspect(d,n)) for n in (42,43)}
    all_rows = by["42"]+by["43"]
    summary={k:summarize(v) for k,v in by.items()}
    summary["combined"]=summarize(all_rows)
    with (d/"state_flip.json").open("x", encoding="utf-8") as file:
        json.dump(dict(summary=summary,rows=all_rows),file,indent=2,allow_nan=False)
    print(json.dumps(dict(stage="checked",summary=summary["combined"])))
