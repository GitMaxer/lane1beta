"""Detached controlled chart stress; no native tick or learning claim."""
import argparse,json,time
from pathlib import Path
import numpy as np
from geometry import (ROLE,CONTEXT,CONTEXT_AMPLITUDE,centered,unit,view,
                      tangent,dual_tangent,proposal_pack)

def run(seed,cases=256):
    r=np.random.default_rng(seed);cos={k:[] for k in ("full","role","dual","wrong")}
    max_role_err=0.;lower=1.;admitted=0;worst_sum=0.;worst_l2=0.;worst_dose=0.
    start=time.process_time()
    for _ in range(cases):
        n=64;alpha=r.normal(size=(n,7));ff=r.normal(size=(n,64))
        g=r.uniform(.2,1.8,n);u=unit(centered(g));br=r.normal(size=7)
        mask=np.arange(64)%7==np.arange(7)[:,None]
        ct=r.normal(size=(7,64))*mask;w=np.zeros(7)
        br2=br.copy();br2[list(CONTEXT)]=r.normal(size=4)
        ct2=ct.copy();ct2[list(CONTEXT)]=r.normal(size=(4,64))*mask[list(CONTEXT)]
        directions=[]
        for b,c in ((br,ct),(br2,ct2)):
            role=tangent(view(alpha,b,ff,c,w,ROLE),u)
            ctx=view(alpha,b,ff,c,w,CONTEXT)
            dual=dual_tangent(role,ctx,u)
            max_role_err=max(max_role_err,abs(float(role@dual)-np.sqrt(1-CONTEXT_AMPLITUDE**2)))
            directions.append(dict(full=tangent(view(alpha,b,ff,c,w,range(7)),u),
               role=role,dual=dual,wrong=dual_tangent(view(alpha,b,ff,c,w,(2,4,5)),
                                                      view(alpha,b,ff,c,w,(0,1,3,6)),u)))
            specs={k:(k,w) for k in ("full","role","dual","wrong","random")}
            ys,t,d=proposal_pack(g,alpha,b,ff,c,specs,r.normal(size=n))
            if t:
                admitted+=1
                for y in ys.values():
                    worst_sum=max(worst_sum,abs(float(y.astype(float).sum()-g.sum())))
                    worst_l2=max(worst_l2,abs(float(np.linalg.norm(y.astype(float))-np.linalg.norm(g))))
                worst_dose=max(worst_dose,max(d.values())-min(d.values()))
        for k in cos:cos[k].append(float(directions[0][k]@directions[1][k]))
        lower=min(lower,cos["dual"][-1])
    assert max_role_err<1e-11
    assert lower>=1-2*CONTEXT_AMPLITUDE**2-1e-11
    assert min(cos["role"])>1-1e-11
    return dict(seed=seed,cases=cases,chart_admitted=admitted,chart_attempts=2*cases,
          cosine={k:dict(mean=float(np.mean(v)),minimum=float(min(v)),maximum=float(max(v))) for k,v in cos.items()},
          max_role_coefficient_error=max_role_err,worst_sum_error=worst_sum,worst_l2_error=worst_l2,
          worst_matched_rotation_dose_error=worst_dose,cpu_seconds=time.process_time()-start,physical_ticks=0)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    out=dict(physical_ticks=0,rows=[run(s) for s in (19301,19307,19311,19313)])
    a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(json.dumps(out,indent=2))
