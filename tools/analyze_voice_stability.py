"""Cross-state feature geometry with no fitting and no model instantiation."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from rescore_population_credit import load, select, require


def measure(d,seed):
    import torch
    import torch.nn.functional as F
    import numpy as np
    live=d/f"live{seed}_r1"
    records=load(d,live.name)
    observed=select(load(d,f"fit{seed}"),"observation")
    fit=torch.load(d/f"fit{seed}.pt",map_location="cpu",weights_only=True)
    warm=fit["train"].double()
    cold=select(records,"onset",arm="train")
    held=select(records,"onset",arm="base")
    require(len(observed)==len(cold)==len(warm)==16 and len(held)==32,"Cohort mismatch")
    require([r["prompt"] for r in cold]==[r["prompt"] for r in observed]
            and fit["targets"]==[r["target"] for r in cold],"Misordered targets")
    def features(group):
        xs=[]
        for r in group:
            with np.load(live/("{arm}_{condition}_{index}.npz".format(**r))) as f:
                x=torch.from_numpy(f["x"])
            torch.testing.assert_close(x@fit["weights"]["frozen"],torch.tensor(r["address"]["scores"]))
            xs.append(x.double())
        return torch.stack(xs)
    x=features(cold)
    y=features(held)
    labels=torch.tensor(fit["targets"])
    matching=torch.tensor([r["target"] for r in held])[:,None]==labels
    require(bool((matching.sum(1)==4).all()),"Unbalanced answers")
    result={}
    for name,i,j in [("afferent",0,64),("history",64,128),("transition",128,384),
                     ("population",384,512),("rate",512,516)]:
        def norm(t):
            return F.normalize(t[:,i:j],dim=1)
        a,b,c=map(norm,(x,warm,y))
        same=(a*b).sum(1)
        same_prompt_advantage=same-((a@b.T).sum(1)-same)/(len(same)-1)
        def contrast(train):
            sim=c@train.T
            own=(sim*matching).sum(1)/matching.sum(1)
            other=(sim*~matching).sum(1)/(~matching).sum(1)
            return dict(same=float(own.mean()),other=float(other.mean()),
                        difference=float((own-other).mean()))
        result[name]=dict(cold_to_warm_cos=float(same.mean()),
                same_prompt_advantage=float(same_prompt_advantage.mean()),
                cold_to_test=contrast(a),warm_to_test=contrast(b),
                train_median=float(x[:,i:j].norm(dim=1).quantile(.5)),
                warm_median=float(warm[:,i:j].norm(dim=1).quantile(.5)),
                test_median=float(y[:,i:j].norm(dim=1).quantile(.5)))
    return result


if __name__=="__main__":
    voice.verify_limiter()
    import torch,json
    torch.set_num_threads(1)
    directory=Path(sys.argv[1])
    results={str(s):measure(directory,s) for s in (42,43)}
    with (directory/"geometry.json").open("x",encoding="utf-8") as f:
        json.dump(results,f,indent=2,allow_nan=False)
    voice.record(stage="checked",seeds=list(results))
