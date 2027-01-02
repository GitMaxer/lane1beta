"""Paired early exit once exact upper meets FIT-only certified lower rank."""
import argparse,json,lzma
from pathlib import Path
from time import perf_counter
import numpy as np
from .stable_subspace import select_stable_subspace
from .stable_rank_bound import search_rank_upper,verify_upper_certificate
from .benchmark_stable_subspace import fold_bases
from .chart_influence import fit_influence
from .benchmark_wisdm_interspace import arrays,SEEDS
from .wisdm_interspace import VERSION,WISDM_SHA

def run(doc,prior):
    if doc["version"]!=VERSION or doc["inner_sha"]!=WISDM_SHA:raise ValueError("pinned descriptors")
    g,act,data=arrays(doc);users=sorted(set(g));activities=sorted(set(act));rows=[]
    unresolved={(r["seed"],r["device"],r["activity"])for r in prior if r["dataset"]=="wisdm"and r["scope"]=="local_known"
                and r["arm"]=="arbitrary"and r["rank_upper_bound"]>r["selected_rank"]}
    for seed in SEEDS:
        rng=np.random.default_rng(seed);u=rng.permutation(users);aid=rng.permutation(activities)
        fi=np.flatnonzero(np.isin(g,u[:20])&np.isin(act,aid[:12]))
        for source,target in (("phone","watch"),("watch","phone")):
            X=data[source,"invariant"].mean(axis=1);Y=data[target,"invariant"].mean(axis=1)
            for activity in aid[:12]:
                if (seed,source,activity)not in unresolved:continue
                f=fi[act[fi]==activity];rank=min(4,len(set(g[f]))-3)
                base=fit_influence(X[f],Y[f],g[f],task="wisdm",kind="rank",rank=rank,
                                   scale_reference=(X[fi],Y[fi],g[fi]))
                q=base.base.model.Q;fold=fold_bases(base);sub=select_stable_subspace(q,fold)
                out={}
                for early in ((False,True)if len(rows)%2==0 else (True,False)):
                    t0=perf_counter();p=search_rank_upper(q,fold,known_feasible_rank=sub.rank,early_stop=early)
                    ms=1000*(perf_counter()-t0)
                    assert verify_upper_certificate(q,fold,p.certificate,expected_threshold=.80)
                    out[str(early)]=dict(ms=ms,candidates=p.candidates_evaluated,upper=p.final_upper,
                      digest=p.certificate.digest,weights_counts=p.certificate.weights_counts,
                      eigenvalues=p.certificate.mixture_eigenvalues,tail_bound=p.certificate.tail_rayleigh_upper)
                assert out["False"]["upper"]==out["True"]["upper"]
                rows.append(dict(seed=seed,device=source,activity=activity,stable_rank=sub.rank,
                                 prior_upper=sub.rank_upper_bound,complete=out["False"],early=out["True"]))
    return rows

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--descriptors",type=Path,required=True)
    p.add_argument("--prior",type=Path,required=True);a=p.parse_args()
    prior=json.loads(lzma.decompress(a.prior.read_bytes()))["rows"]
    rows=run(json.loads(a.descriptors.read_bytes()),prior)
    print(json.dumps(dict(version="goa.stable-rank-bound.early-v1",rows=rows),sort_keys=True,indent=2))
