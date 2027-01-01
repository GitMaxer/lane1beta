"""Strong target-only split control: same preregistered candidate partitions,
same target fit/cal and separate guard, no source prior and no held tuning.
All candidate family fits share a fixed total LS budget.
"""
import numpy as np
import math
from ..purple_hkb_deep_law_jan01.models import select,CAL_MAE,CAL_MAX,WORK_CAP,BYTE_CAP
from ..purple_hkb_local_tt_jan01.patch import Block
from ..purple_hkb_patch_bank_jan01.bank import heap
from ..purple_hkb_mixed_transfer_jan01.gate import errors,EPS,DELTA
from .fixture import CANDIDATES
from .gate import mask_for,domain_levels,full_support
def local_split(target,guard,seed):
    data,_=target.arrays(8);fx,fy=data["fit"];cx,cy=data["validate"];gd,_=guard.arrays(8);gx,gy=gd["validate"]
    out={}
    for family in ("tt","rule","memo"):
        cand=[];mm={};limit=WORK_CAP//(2*len(CANDIDATES))
        for k,m in CANDIDATES:
            specs=[];detail={}
            for v in (0,1):
                leaf=(0,k,m,v);a=mask_for(fx,*leaf);b=mask_for(cx,*leaf)
                x=fx[a];z=cx[b];levels=domain_levels(*leaf)
                if len(x)<6 or len(z)<12 or not full_support(z,*leaf):
                    detail[str(v)]=dict(ok=False,reason="support",fit=len(x),cal=len(z),work=0);continue
                block=Block(tuple((j,tuple(sorted(vs)))for j,vs in enumerate(levels)if len(vs)!=[4,4,4,4,4,2][j]))
                s,q=select(family,block.reduce(x),fy[a],block.reduce(z),cy[b],seed+k*32+m*2+v,shape=block.shape(),work_cap=limit)
                ok=False
                if s is not None:
                    e=errors(s,block.reduce(z),cy[b]);f=errors(s,block.reduce(x),fy[a]);ok=bool(np.all(np.isfinite(e))and e.max()<=EPS and np.all(np.isfinite(f))and f.mean()<=CAL_MAE and f.max()<=CAL_MAX)
                detail[str(v)]=dict(**q,ok_target_cal=ok,fit=len(x),cal=len(z))
                if ok:specs.append((v,s,block,float(e.max())))
            mm[f"{k}:{m}"]=detail
            if len(specs)==2:
                # Proof/handle/layout overhead conservatively 256 B/leaf.
                bytes_=heap(tuple(s for v,s,b,q in specs))+512
                if bytes_<=BYTE_CAP:cand.append((max(x[3]for x in specs),k,m,specs,bytes_))
        selected=min(cand,key=lambda x:x[:3])if cand else None;active=[];gmeta={}
        if selected:
            _,k,m,specs,_=selected
            for v,s,block,q in specs:
                leaf=(0,k,m,v);a=mask_for(gx,*leaf);e=errors(s,block.reduce(gx[a]),gy[a]);rank=int(math.ceil((len(e)+1)*(1-DELTA)));q=float(np.sort(e)[rank-1])if len(e)>=12 and 0<rank<=len(e)else float("inf")
                ok=bool(full_support(gx[a],*leaf)and np.isfinite(q)and q<=EPS)
                if ok:active.append(v)
                gmeta[str(v)]=dict(n=int(a.sum()),q=q if np.isfinite(q)else None,active=ok)
        out[family]=dict(selected=None if selected is None else selected[1:3],guard_active=active,guard=gmeta,
                         work=sum(v.get("work",0)for m in mm.values()for v in m.values()),heap=0 if selected is None else selected[4],candidates=mm)
    return out
