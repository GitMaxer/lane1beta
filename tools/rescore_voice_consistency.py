"""Independently count fixed-feature and free choices in the repeatability study."""
import json
from pathlib import Path
import math
from statistics import mean
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from rescore_population_credit import load, require, select, indexed, compare


def stats(folder,seed):
    source = indexed(select(load(folder,f"live{seed}_r1"),"onset",arm="base"))
    log = load(folder,f"consistency{seed}")
    forks = indexed(select(load(folder,f"fork{seed}"),"fork"))
    require(log[-1]["seed"] == seed, "Mismatched seed")
    results = {}
    for arm in ("original","paired","same_label"):
        fit,=select(log,"fit",arm=arm)
        require(fit["n"]==16,"Incomplete train support")
        if arm=="original":
            require(log[-1]["projector"]==fit["W"] and not fit["delta"], "Frozen weights changed")
        else:
            require(fit["delta"]>0, "Missing candidate")
        fixed = {}
        for side in ("source","donor"):
            rows = indexed(select(log,"fixed",arm=arm,side=side))
            hits, nll = 0, []
            for key, r in rows.items():
                ref=forks[key][side]
                ids, scores = r["ids"], r["scores"]
                require(ids==ref["address"]["ids"] and len(ids)==len(scores)
                        and r["target"]==ref["target"], "Unexpected target/vocabulary")
                if arm=="original":
                    require(all(abs(a-b)<1.e-5 for a,b in zip(scores,ref["address"]["scores"],strict=True)),
                            "Anchor changed")
                hits += ids[scores.index(max(scores))]==r["target"]
                m = max(scores)
                nll.append(m - scores[ids.index(r["target"])] + math.log(sum(math.exp(s-m) for s in scores)))
            fixed[side]=dict(n=len(rows),first=hits,nll=mean(nll))
        free = source if arm=="original" else indexed(select(log,"generation",arm=arm))
        require(all(r["ids"][0]==r["address"]["winner"] and r["coverage"] for r in free.values()),
                "Non-neural choice")
        results[arm] = dict(fit=fit, fixed=fixed, free=compare(free,source))
    return results


if __name__=="__main__":
    folder=Path(sys.argv[1])
    summary={str(n):stats(folder,n) for n in (42,43)}
    with (folder/"consistency.json").open("x", encoding="utf-8") as file:
        json.dump(summary,file,indent=2,allow_nan=False)
    print(json.dumps(dict(stage="checked",seeds=list(summary))))
