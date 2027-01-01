"""A02 preregistered simulation: no model sees held pairs during fit/cal.
Context shift is a separate negative, not tuned after results.
"""
from pathlib import Path
import json
import numpy as np
from .geometry import make_geometry
from .benchmark_geometry import points
from .learned_spectrum import Metric,fit,spectrum,pair_score

def rmse(a,b):return float(np.sqrt(np.mean((a-b)**2)))

def run():
    rows=[]
    for seed in range(7201,7213):
        rng=np.random.default_rng(seed)
        B=rng.normal(size=(4,4));A=.75*np.eye(4)+B.T@B/3
        law=Metric(A,1.2,11)
        # Deliberately changed context, same coordinate range.
        other=Metric(1.7*A,.25,11)
        f1,f2=points(rng,256),points(rng,256)
        c1,c2=points(rng,128),points(rng,128)
        h1,h2=points(rng,512),points(rng,512)
        true=law.similarity(h1,h2);negative=other.similarity(h1,h2)
        obs=np.clip(law.similarity(f1,f2)*np.exp(rng.normal(0,.025,256)),1e-10,1.)
        m=fit(f1,f2,obs)
        cal=law.similarity(c1,c2)
        # Predefined law acceptance; no held outcomes used.
        allowed=rmse(m.similarity(c1,c2),cal)<.03
        for dim in (64,256,512):
            choices=[]
            for name in ("local","mixed","dense"):
                g=spectrum(m,seed+10000,name,dim)
                score=rmse(pair_score(g,c1,c2),cal)
                choices.append((score,name,g))
                rows.append(dict(seed=seed,dim=dim,name="learned_"+name,cal=score,held=rmse(pair_score(g,h1,h2),true),
                    shifted=rmse(pair_score(g,h1,h2),negative),selected=False,protected=int((~g.support([.1,0.,0.,0.,0.])).sum()*2),law_accepted=allowed))
            score,name,g=min(choices,key=lambda a:(a[0],a[1]))
            rows.append(dict(seed=seed,dim=dim,name="cal_selected",layout=name,cal=score,held=rmse(pair_score(g,h1,h2),true),shifted=rmse(pair_score(g,h1,h2),negative),selected=True,protected=int((~g.support([.1,0.,0.,0.,0.])).sum()*2),law_accepted=allowed))
            for name in ("local","dense"):
                g=make_geometry(seed+10000,name,dimension=dim)
                rows.append(dict(seed=seed,dim=dim,name="fixed_"+name,cal=rmse(pair_score(g,c1,c2),cal),held=rmse(pair_score(g,h1,h2),true),shifted=rmse(pair_score(g,h1,h2),negative),selected=False,protected=int((~g.support([.1,0.,0.,0.,0.])).sum()*2),law_accepted=allowed))
            rows.append(dict(seed=seed,dim=dim,name="raw_fitted_law",cal=rmse(m.similarity(c1,c2),cal),held=rmse(m.similarity(h1,h2),true),shifted=rmse(m.similarity(h1,h2),negative),selected=False,protected=None,law_accepted=allowed))
    summary={}
    for dim in (64,256,512):
        for name in sorted({r["name"]for r in rows}):
            z=[r for r in rows if r["dim"]==dim and r["name"]==name]
            summary[f"{dim}/{name}"]={k:float(np.mean([r[k]for r in z])) for k in ("cal","held","shifted")}
            if name=="cal_selected":summary[f"{dim}/{name}"]["choices"]={s:sum(r["layout"]==s for r in z)for s in ("local","mixed","dense")}
    return dict(scope="simulated observed stationary physical kernel, shifted-law negative; no native evidence",rows=rows,summary=summary)

if __name__=="__main__":
    d=run();Path(__file__).with_name("A02_RESULTS.json").write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
    print(json.dumps(d["summary"],indent=2))
