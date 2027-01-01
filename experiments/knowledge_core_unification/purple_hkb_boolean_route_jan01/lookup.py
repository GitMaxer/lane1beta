"""Prior-assisted unrestricted categorical pair lookup (branch-and-bound).
Finds arbitrary routing bitmasks, not Boolean formula candidates. No held or
guard used in discovery. Exact fit SSE lower bound and fixed LS budget.
"""
from itertools import combinations
from time import perf_counter
import numpy as np
from ..purple_hkb_deep_law_jan01.models import WORK_CAP
from ..purple_hkb_patch_bank_jan01.bank import SHAPE
from ..purple_hkb_packed_domains_jan01.domains import slots
from ..purple_hkb_mixed_transfer_jan01.gate import EPS
from .routes import AXES,code

def design(lib,f,x):
    base=lib.base(f);cores=base.arrays();axis=lib.axis(f);n=len(x);l=np.ones((n,1));r=np.ones((n,1))
    for j in range(axis):l=np.einsum("ma,amb->mb",l,cores[j][:,x[:,j],:])
    for j in range(len(cores)-1,axis,-1):r=np.einsum("amb,mb->ma",cores[j][:,x[:,j],:],r)
    return np.einsum("ma,mb->mab",l,r).reshape(n,-1)
def discover(tape,lib,i=0):
    t=perf_counter();data,_=tape.arrays(8);fx,fy=data["fit"];cx,cy=data["validate"]
    a=slots(fx)==i;b=slots(cx)==i;x=fx[a];y=fy[a]-.5;cal=cx[b];A=[design(lib,f,x)for f in range(2)]
    pairs=list(combinations(AXES,2));limit=(WORK_CAP*4//5)//len(pairs);seen=set();metrics=[]
    for k,j in pairs:
        n=SHAPE[k]*SHAPE[j];p=x[:,k]*SHAPE[j]+x[:,j];q=cal[:,k]*SHAPE[j]+cal[:,j]
        info=dict(axes=(k,j),visits=0,pruned=0,work=0,complete=0,truncated=False)
        if set(map(int,q))!=set(range(n)):
            info["reason"]="missing target cal pair support";metrics.append(info);continue
        buckets=[np.flatnonzero(p==v)for v in range(n)]
        order=sorted(range(n),key=lambda v:(-len(buckets[v]),v))
        # Same shape/rank fit as route gate. SSE bound is monotone: no
        # exact (max<=EPS) full fit can exist after exceeding N*EPS².
        budget=len(x)*EPS**2*1.0001
        def feasible(indices,f):
            if len(indices)<=4:return True
            used=int(len(indices)*16)
            if info["work"]+used>limit:info["truncated"]=True;return False
            info["work"]+=used
            aa=A[f][indices];yy=y[indices]
            beta=np.linalg.lstsq(aa,yy,rcond=None)[0];e=aa@beta-yy
            return float(e@e)<=budget
        def visit(level,m,ff,gg,f0):
            if info["truncated"]:return
            info["visits"]+=1
            if level==len(order):
                if len(ff)>=6 and len(gg)>=6 and m!=0 and m!=(1<<n)-1:
                    # Complete masks go to actual exact fit/cal gate.
                    seen.add(code(k,j,m));info["complete"]+=1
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
    return tuple(sorted(seen)),dict(work=sum(x["work"]for x in metrics),wall_ms=(perf_counter()-t)*1000,pairs=metrics,candidates=len(seen))
