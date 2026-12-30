"""Deterministic synthetic recovery/ablation. Not natural-language performance."""
from __future__ import annotations
import argparse
import json
import numpy as np
from ..schema import LABELS
from .projector import Annotation, Example, Projector, Policy, SCHEMA_SHA

VIEWS=("signal64","composition64","depth64")


def fixture(seed=2026, counts=(640,224,224)):
    rng=np.random.default_rng(seed)
    maps=[np.linalg.qr(rng.normal(size=(64,64)))[0] for _ in VIEWS]
    splits=[]
    # Distinct groups, independent dense latent categories; all 64 surveyed.
    # Three independently informative observations, no hidden label in inference.
    for s,n in enumerate(counts):
        rows=[]
        for i in range(n):
            known=rng.random(64)<.78
            occ=rng.dirichlet([.65,.65,.65],64)
            # Equal signed cue, different triangle: explicit neutral vs conflict.
            special=rng.random(64)
            occ[special<.10]=(0,1,0)
            occ[(special>=.10)&(special<.20)]=(.5,0,.5)
            level=rng.integers(0,64,64)
            latent=(known*(occ[:,2]-occ[:,0]),known*occ[:,1],known*(1+level/63))
            x={k:v@a+rng.normal(0,.012,64) for k,v,a in zip(VIEWS,latent,maps)}
            a={k:Annotation(tuple(occ[j]),int(level[j])) if known[j] else Annotation(None)
               for j,k in enumerate(LABELS)}
            rows.append(Example(f"{s}/{i}",f"{s}/{i}",x,a))
        splits.append(rows)
    return splits


def select(rows,views):
    return [Example(r.identity,r.group,{k:r.views[k] for k in views},dict(r.annotations)) for r in rows]


def assess(model,rows):
    n=nk=accepted=accepted_known=bad=false_accept=levels=level_bad=0
    tv=[]; raw_tv=[]; neutral=[]; mixed=[]; per_axis={k:[0,0,0] for k in LABELS}
    for r in rows:
        prop=model.predict(r.views)
        raw=model.raw_diagnostics(r.views)
        for i,k in enumerate(LABELS):
            if k not in r.annotations: continue
            a=r.annotations[k]; n+=1; nk+=a.occupancy is not None
            if a.occupancy is not None and k in raw:
                e=.5*np.abs(np.array(raw[k])-a.occupancy).sum()
                raw_tv.append(float(e))
                if a.occupancy==(0,1,0): neutral.append(float(e))
                if a.occupancy==(.5,0,.5): mixed.append(float(e))
            if not prop.known[i]: continue
            accepted+=1; per_axis[k][0]+=1
            if a.occupancy is None:
                false_accept+=1; bad+=1; per_axis[k][1]+=1; continue
            accepted_known+=1
            e=float(.5*np.abs(np.array(prop.occupancy[i])-a.occupancy).sum())
            tv.append(e)
            if e>model.policy.occupancy_tolerance: bad+=1; per_axis[k][1]+=1
            if prop.level_prediction[i] is not None and a.level is not None:
                levels+=1; per_axis[k][2]+=1
                level_bad+=abs(prop.level_prediction[i]-a.level)>model.policy.ordinal_tolerance
    avg=lambda a:float(np.mean(a)) if a else None
    return dict(surveyed=n,known=nk,withheld=n-nk,admitted_axes=sum(a["admitted"] for a in model.audit.values()),
                accepted=accepted,accepted_known=accepted_known,coverage=accepted_known/max(nk,1),
                invalid_accepted=bad,selective_risk=bad/accepted if accepted else None,
                false_accept_unknown=false_accept,unknown_accept_rate=false_accept/max(n-nk,1),
                accepted_tv=avg(tv),raw_tv=avg(raw_tv),raw_neutral_tv=avg(neutral),raw_mixed_tv=avg(mixed),
                level_predictions=levels,level_bad=level_bad,level_error_rate=level_bad/levels if levels else None,
                test_axes_with_acceptance=sum(v[0]>0 for v in per_axis.values()),
                per_axis={k:dict(accepted=v[0],bad=v[1],levels=v[2]) for k,v in per_axis.items()})


def run(seed):
    tr,ca,te=fixture(seed)
    result={}
    # Predeclared fixed arms. All scored against identical held observations.
    for name,views,scalar in (("single64",VIEWS[:1],False),("joint128",VIEWS[:2],False),
                              ("joint192_scalar",VIEWS,True),("joint192_triads",VIEWS,False)):
        t,c,e=[select(rows,views) for rows in (tr,ca,te)]
        model=Projector(views,Policy(),scalar_ablation=scalar).fit(t,c)
        result[name]=assess(model,e)
        ood={k:np.full(64,1000.) for k in views}
        result[name]["ood_accepts"]=sum(model.predict(ood).known)
        result[name]["calibration"]=model.audit
    # Label-shuffle control: preserve the features and marginal labels, break alignment.
    rng=np.random.default_rng(seed+99)
    order=rng.permutation(len(tr))
    shuffled=[Example(r.identity,r.group,dict(r.views),dict(tr[int(j)].annotations)) for r,j in zip(tr,order)]
    result["shuffled_control"]=assess(Projector(VIEWS).fit(shuffled,ca),te)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True)
    p.add_argument("--seeds",nargs="+",type=int,default=[2026,2027,2028])
    a=p.parse_args()
    report=dict(schema_sha=SCHEMA_SHA,evidence_class="synthetic_latent_recovery_only",
                seeds={str(seed):run(seed) for seed in a.seeds})
    with open(a.out,"w") as f: json.dump(report,f,indent=2,allow_nan=False)
    for seed,arms in report["seeds"].items():
        for name,m in arms.items():
            print(seed,name,{k:m[k] for k in ("admitted_axes","coverage","selective_risk","raw_tv","raw_mixed_tv","level_predictions","level_error_rate")},flush=True)


if __name__=="__main__": main()
