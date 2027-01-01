"""Target-only local controls under same data and total model cap.
No held labels; local fit/cal selection precedes disjoint guard.
"""
from statistics import median
import numpy as np
from ..purple_hkb_deep_law_jan01.models import select,CAL_MAE,CAL_MAX,WORK_CAP,BYTE_CAP
from ..purple_hkb_patch_bank_jan01.bank import heap
from ..purple_hkb_packed_domains_jan01.domains import DOMAINS,D,slots
from .gate import errors,EPS,DELTA,full_support
def local_controls(target,guard,seed):
    data,_=target.arrays(8);fx,fy=data["fit"];cx,cy=data["validate"];gd,_=guard.arrays(8);gx,gy=gd["validate"]
    out={}
    for family in ("tt","rule","memo"):
        prelim={};rr={}
        for i,b in enumerate(DOMAINS):
            fm=slots(fx)==i;cm=slots(cx)==i
            x=b.reduce(fx[fm]);z=b.reduce(cx[cm])
            s,m=select(family,x,fy[fm],z,cy[cm],seed+i,shape=b.shape(),work_cap=WORK_CAP//D)
            if s is not None:
                e=errors(s,z,cy[cm]);f=errors(s,x,fy[fm])
                ok=bool(len(x)>=8 and len(z)>=12 and full_support(cx[cm],i)and f.mean()<=CAL_MAE and f.max()<=CAL_MAX and np.all(np.isfinite(e))and e.max()<=EPS)
                if ok:prelim[i]=s
            else:ok=False
            rr[str(i)]=dict(ok_target_cal=ok,**m)
        # Match model-budget cap before independent guard outcomes; each
        # retained Spec gets a conservative 256B source proof/metadata allowance.
        ordered=sorted(prelim,key=lambda i:(rr[str(i)]["cal_max"],i));chosen={}
        for i in ordered:
            trial={**chosen,i:prelim[i]}
            if heap(tuple(trial.values()))+256*len(trial)<=BYTE_CAP:chosen=trial
        final=[]
        for i,s in chosen.items():
            b=DOMAINS[i];gm=slots(gx)==i;e=errors(s,b.reduce(gx[gm]),gy[gm])
            q=float(e.max())if len(e)>=12 else float("inf")
            if full_support(gx[gm],i)and q<=EPS:final.append(i)
            rr[str(i)]["guard_q"]=q if np.isfinite(q)else None
        out[family]=dict(target_cal=list(prelim),budget_selected=list(chosen),guard_active=final,work=sum(m["work"]for m in rr.values()),domains=rr,
                         retained_heap=heap(tuple(chosen[i]for i in final))+256*len(final))
    return out
