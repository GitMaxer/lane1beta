"""Bounded arbitrary 2/3-axis lookup using actual target fit+selection-cal.

Branch-and-bound necessary SSE limit for both observed partitions. Final
actual fit remains fit-only; selection-cal/independent guard must span full
scope. No guard labels/held queries used in discovery.
"""
from itertools import combinations
from time import perf_counter
import numpy as np
from ..purple_hkb_deep_law_jan01.models import WORK_CAP
from ..purple_hkb_patch_bank_jan01.bank import SHAPE
from ..purple_hkb_packed_domains_jan01.domains import slots
from ..purple_hkb_mixed_transfer_jan01.gate import EPS
from ..purple_hkb_boolean_route_jan01.lookup import design
from .routes import AXES,lookup
MAX_VISITS=50000
def indices(x,axes):
    p=np.zeros(len(x),dtype=int)
    for k in axes:p=p*SHAPE[k]+x[:,k]
    return p
def discover(tape,lib,i=0,max_arity=3):
    t=perf_counter();data,_=tape.arrays(8);fx,fy=data["fit"];cx,cy=data["validate"]
    a=slots(fx)==i;b=slots(cx)==i;f=fx[a];cal=cx[b];x=np.concatenate((f,cal));y=np.concatenate((fy[a],cy[b]))-.5;nf=len(f)
    A=[design(lib,z,x)for z in range(2)];axis_sets=[z for n in range(2,max_arity+1)for z in combinations(AXES,n)]
    limit=(WORK_CAP*3//5)//len(axis_sets);seen=set();metrics=[]
    for axes in axis_sets:
        n=int(np.prod([SHAPE[k]for k in axes]));p=indices(x,axes);q=indices(cal,axes)
        info=dict(axes=axes,visits=0,pruned=0,work=0,complete=0,truncated=False)
        if set(map(int,q))!=set(range(n)):
            info["reason"]="missing target selection-cal joint support";metrics.append(info);continue
        buckets=[np.flatnonzero(p==v)for v in range(n)];order=sorted(range(n),key=lambda v:(-len(buckets[v]),v));budget=len(x)*EPS**2*1.0001
        def feasible(z,fam):
            if len(z)<=4:return True
            used=int(len(z)*16)
            if info["work"]+used>limit:info["truncated"]=True;return False
            info["work"]+=used
            aa=A[fam][z];yy=y[z];beta=np.linalg.lstsq(aa,yy,rcond=None)[0];e=aa@beta-yy
            return float(e@e)<=budget
        def visit(level,m,ff,gg,f0):
            if info["truncated"]:return
            info["visits"]+=1
            if info["visits"]>MAX_VISITS:info["truncated"]=True;return
            if level==len(order):
                if min(int((ff<nf).sum()),int((gg<nf).sum()))>=6 and min(int((ff>=nf).sum()),int((gg>=nf).sum()))>=12 and 0<m<(1<<n)-1:
                    seen.add(lookup(axes,m));info["complete"]+=1
                return
            v=order[level];z=buckets[v]
            for side in ((0,)if v==0 else (0,1)):
                if side==0:
                    u=np.concatenate((ff,z))
                    if feasible(u,f0):visit(level+1,m|(1<<v),u,gg,f0)
                    else:info["pruned"]+=1
                else:
                    u=np.concatenate((gg,z))
                    if feasible(u,1-f0):visit(level+1,m,ff,u,f0)
                    else:info["pruned"]+=1
        for f0 in (0,1):visit(0,0,np.empty(0,dtype=int),np.empty(0,dtype=int),f0)
        metrics.append(info)
    return tuple(sorted(seen)),dict(work=sum(x["work"]for x in metrics),wall_ms=(perf_counter()-t)*1000,pairs=metrics,candidates=len(seen),max_arity=max_arity,fit_cal_only=True)
