"""Independently reconstruct the conditional margin shift. Pure stdlib, no fit."""
import json
import math
from pathlib import Path
from statistics import mean
import sys
sys.path.insert(0, str(Path(__file__).parent.resolve()))
from rescore_population_credit import load, require, select


def evaluate(a,b):
    require(a["prompt"].partition(". ")[0] == b["prompt"].partition(". ")[0]
            and a["target"] != b["target"], "Not an intervention on the role question")
    x, y = a["address"], b["address"]
    require(x["ids"] == y["ids"], "Different vocabularies")
    ids = x["ids"]
    i,j = ids.index(a["target"]), ids.index(b["target"])
    for r in (a,b):
        score = r["address"]["scores"]
        require(ids[score.index(max(score))] == r["ids"][0] and r["coverage"], "No free choice")
        require(r["full"] == (r["expected"] == r["answer"] and r["finish"] == "learned_eos"),
                "Full answer mismatch")
    for v in x,y:
        for index,s in enumerate(v["scores"]):
            require(abs(sum(z["logits"][index] for z in v["blocks"].values()) - s) < 1e-5,
                    "Unexplained component")
    def gap(scores):
        return scores[i]-scores[j]
    contributions = {k:gap(x["blocks"][k]["logits"])-gap(y["blocks"][k]["logits"])
                     for k in x["blocks"]}
    delta = gap(x["scores"])-gap(y["scores"])
    require(abs(sum(contributions.values())-delta)<1e-5, "Margin shift mismatch")
    changed = {}
    for block, keys in dict(population=("population",), transition=("transition",),
                            current_history=("current","history"),
                            sensory=("current","history","transition"), rate=("rate",),
                            all=tuple(x["blocks"])).items():
        logits = [sum((y if k in keys else x)["blocks"][k]["logits"][index] for k in x["blocks"])
                  for index in range(len(ids))]
        changed[block] = ids[logits.index(max(logits))]
    require(changed["all"] == b["ids"][0], "All-block reconstruction mismatch")
    s,t = (set(map(tuple, r["fired"])) for r in (a,b))
    require(s and t, "Empty zonal raster")
    return dict(correct=a["full"], alternative_correct=b["full"],
                different=a["ids"][0]!=b["ids"][0], both=a["full"] and b["full"],
                original=a["ids"][0], donor=b["ids"][0], same_dwell=a["onset_ticks"]==b["onset_ticks"],
                same_raster=a["raster"]==b["raster"], same_ff=a["ff"]==b["ff"],
                same_population=s==t, disjoint=not s.intersection(t),
                jaccard=len(s & t)/len(s | t), delta=delta,
                contributions=contributions, switched=changed)


def summarize(rows):
    if not rows:
        return {"n": 0}
    out = {k:sum(r[k] for r in rows) for k in ("correct","alternative_correct","both",
            "different","same_dwell","same_raster","same_population","disjoint","same_ff")}
    out.update(n=len(rows), jaccard=mean(r["jaccard"] for r in rows),
               delta=mean(r["delta"] for r in rows),
               components={k:mean(r["contributions"][k] for r in rows) for k in rows[0]["contributions"]},
               transfer={k:sum(r["both"] and r["switched"][k]==r["donor"] for r in rows)
                         for k in rows[0]["switched"]},
               distinct_transfer={k:sum(r["different"] and r["switched"][k]==r["donor"] for r in rows)
                                  for k in rows[0]["switched"]})
    return out


def read_rows(directory, seed):
    log = load(directory, f"fork{seed}")
    spec, = select(log, "spec")
    source = select(load(directory,f"live{seed}_r1"), "onset", arm="base")
    original = {r["prompt"]:r for r in source}
    forks = select(log, "fork")
    require(len(forks)==len(source)==len(original)==32 and spec["cfg"]["seed"]==seed,
            "Incomplete session")
    result=[]
    for f,ref in zip(forks,source,strict=True):
        a,b = f["source"],f["donor"]
        require(all(a[k]==v for k,v in ref.items() if k not in ("stage","index","condition","arm","first")),
                "Original branch changed")
        require(f["index"]==ref["index"] and f["condition"]==ref["condition"]
                and original[b["prompt"]]["condition"]==ref["condition"]
                and original[b["prompt"]]["target"]==b["target"],"Wrong pair")
        require((ref["index"]==0)==(f["parent"]==spec["parent"]), "Unexpected reset")
        result.append(dict(seed=seed,condition=f["condition"],index=f["index"],
                           donor_changed_across_states=original[b["prompt"]]["ids"][0]!=b["ids"][0],
                           **evaluate(a,b)))
    return result


if __name__=="__main__":
    directory=Path(sys.argv[1])
    rows=read_rows(directory,42)+read_rows(directory,43)
    summary={}
    groups = {str(n):[r for r in rows if r["seed"]==n] for n in (42,43)}
    groups.update(combined=rows, same_dwell=[r for r in rows if r["same_dwell"]],
                  disjoint=[r for r in rows if r["disjoint"]],
                  identical=[r for r in rows if r["same_raster"]])
    for key, group in groups.items():
        summary[key]=dict(summarize(group), donor_changed_across_states=sum(
                         r["donor_changed_across_states"] for r in group))
    with (directory/"fork.json").open("x", encoding="utf-8") as file:
        json.dump(dict(groups=summary, rows=rows),file,indent=2,allow_nan=False)
    print(json.dumps(dict(stage="checked", summary=summary["combined"])))
